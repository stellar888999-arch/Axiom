"""P1 (2026-08-14, harness `token-meter` 移植): usage 四桶统计。

DeepSeek usage 原始格式: {prompt_tokens, completion_tokens, total_tokens,
prompt_cache_hit_tokens, prompt_cache_miss_tokens} (或嵌套
prompt_tokens_details.cached_tokens)。规范化为四桶:
  uncached (全价输入) / cache_read (前缀命中) / output / input 合计
线程安全累计, 原子落盘 `state/usage_stats.json` (tmp+replace, 跨进程读不损坏),
供 `/api/debug/usage` 查询 — 量化前缀缓存命中率 (P0-1/P0-2 的收益可观测)。

长期统计 (2026-08-15 补, 锚定落地后验证命中率趋势):
  days:   {YYYY-MM-DD: 四桶} 按天聚合 — 看日粒度命中率趋势
  recent: [{ts, input, uncached, cache_read}] 最近 RECENT_MAX 次调用滚动窗口
          — 看单次 miss 尖峰 (如锚定切换/bootstrap 首轮)
snapshot() 附带: daily (最近 14 天, 含每日命中率) + recent_stats
  (窗口内 miss 次数/均值/最大单次 miss)。

⚠️ daemon 与 api_server 双进程都 record → 文件为"最后写者胜" (atomic replace
保证合法 JSON); 主要流量在 daemon, 命中率趋势以 daemon 为准。days/recent 同为
最后写者胜 — 高频写放 daemon, 双进程并发时 recent 可能丢部分条目 (可接受)。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_STATE_DIR: Path | None = None
_lock = threading.RLock()
RECENT_MAX = 300  # 最近调用滚动窗口上限
_stats: dict = {
    "calls": 0,
    "uncached_tokens": 0,
    "cache_read_tokens": 0,
    "output_tokens": 0,
    "input_tokens": 0,
    "days": {},       # {YYYY-MM-DD: {calls, uncached, cache_read, output, input}}
    "recent": [],     # [{ts, input, uncached, cache_read}] 最近 RECENT_MAX 次
}


def set_state_dir(path: str | Path) -> None:
    global _STATE_DIR
    _STATE_DIR = Path(path)


def normalize_usage(usage: dict | None) -> dict:
    """DeepSeek/OpenAI usage → 四桶 {uncached, cache_read, output, input}。

    兼容两种缓存字段格式: 顶层 `prompt_cache_hit_tokens` /
    嵌套 `prompt_tokens_details.cached_tokens`; 均缺失时用
    `prompt_cache_miss_tokens` 反推; 全无缓存字段 → 输入全算 uncached。
    """
    if not usage:
        return {"uncached": 0, "cache_read": 0, "output": 0, "input": 0}
    prompt = int(usage.get("prompt_tokens") or 0)
    output = int(usage.get("completion_tokens") or 0)
    cache_read = int(usage.get("prompt_cache_hit_tokens") or 0)
    if not cache_read:
        details = usage.get("prompt_tokens_details") or {}
        cache_read = int(details.get("cached_tokens") or 0)
    if not cache_read and "prompt_cache_miss_tokens" in usage:
        # 只有 miss 字段**存在**时才反推 — 缺失时 (响应不带缓存统计) 不能把
        # 全部输入算成命中
        miss = int(usage.get("prompt_cache_miss_tokens") or 0)
        cache_read = prompt - miss
    cache_read = max(cache_read, 0)
    uncached = max(prompt - cache_read, 0)
    return {"uncached": uncached, "cache_read": cache_read,
            "output": output, "input": prompt}


def record(usage: dict | None) -> None:
    """线程安全累计一轮调用的 usage + 原子落盘 (失败静默, 不阻塞主流程)。"""
    b = normalize_usage(usage)
    day = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        _stats["calls"] += 1
        _stats["uncached_tokens"] += b["uncached"]
        _stats["cache_read_tokens"] += b["cache_read"]
        _stats["output_tokens"] += b["output"]
        _stats["input_tokens"] += b["input"]
        # 按天聚合 (缺键初始化, 兼容旧文件)
        d = _stats.setdefault("days", {}).setdefault(
            day, {"calls": 0, "uncached": 0, "cache_read": 0,
                  "output": 0, "input": 0})
        d["calls"] += 1
        d["uncached"] += b["uncached"]
        d["cache_read"] += b["cache_read"]
        d["output"] += b["output"]
        d["input"] += b["input"]
        # 最近调用滚动窗口 (锚定切换/首轮 miss 尖峰可观测)
        recent = _stats.setdefault("recent", [])
        recent.append({"ts": datetime.now().isoformat(timespec="seconds"),
                       "input": b["input"], "uncached": b["uncached"],
                       "cache_read": b["cache_read"]})
        if len(recent) > RECENT_MAX:
            del recent[:len(recent) - RECENT_MAX]
        _save_locked()


def _daily_summary(days: dict) -> list[dict]:
    """最近 14 天按天命中率 (旧→新)。"""
    out = []
    for key in sorted(days.keys())[-14:]:
        d = days[key]
        total = d["uncached"] + d["cache_read"]
        out.append({
            "date": key, "calls": d["calls"],
            "input": d["input"], "uncached": d["uncached"],
            "cache_read": d["cache_read"],
            "hit_rate": round(d["cache_read"] / total, 4) if total else None,
        })
    return out


def snapshot() -> dict:
    """当前累计快照 (含命中率计算 + 长期统计)。"""
    with _lock:
        s = json.loads(json.dumps(_stats))
    total = s["uncached_tokens"] + s["cache_read_tokens"]
    s["cache_hit_rate"] = round(s["cache_read_tokens"] / total, 4) if total else None
    days = s.pop("days", {}) or {}
    recent = s.pop("recent", []) or []
    s["daily"] = _daily_summary(days)
    # 最近窗口统计: miss 次数/占比/最大单次 miss
    if recent:
        misses = [r for r in recent if r["uncached"] > 0]
        total_in = sum(r["input"] for r in recent)
        miss_in = sum(r["uncached"] for r in recent)
        s["recent_stats"] = {
            "window": len(recent),
            "miss_calls": len(misses),
            "miss_tokens": miss_in,
            "hit_rate": round((total_in - miss_in) / total_in, 4) if total_in else None,
            "max_single_miss": max(r["uncached"] for r in recent),
        }
    return s


def load() -> dict:
    """载入历史累计 (跨 daemon 重启保留统计)。"""
    global _stats
    p = _stats_path()
    if p is None or not p.exists():
        return _stats
    try:
        with _lock:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                # 旧文件无 days/recent → 补默认键
                data.setdefault("days", {})
                data.setdefault("recent", [])
                _stats = data
    except Exception:
        logger.warning("usage_stats 载入失败, 重置统计", exc_info=True)
    return _stats


def reset() -> None:
    """清零累计 (测试/管理用)。"""
    global _stats
    with _lock:
        _stats = {
            "calls": 0,
            "uncached_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
            "input_tokens": 0,
            "days": {},
            "recent": [],
        }


def _stats_path() -> Path | None:
    d = _STATE_DIR or Path(os.environ.get("AGENT_STATE_DIR", "state"))
    return Path(d) / "usage_stats.json"


def _save_locked() -> None:
    p = _stats_path()
    if p is None:
        return
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(_stats, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)  # 原子替换 — 并发读方永远看到合法 JSON
    except Exception:
        pass  # 统计落盘失败不影响主流程
