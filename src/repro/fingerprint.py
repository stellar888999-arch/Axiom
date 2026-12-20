"""
P11: Checkpoint 指纹 — 三段 SHA256 (code + config + data) 检测 checkpoint 是否 stale。

用法:
    from src.repro.fingerprint import fingerprint, check_stale

    fp = fingerprint()  # → 64-char hex SHA256
    registry.save_checkpoint("main", {..., "_fp": fp})

    data = registry.load_checkpoint("main")
    stale = check_stale(data.get("_fp", ""))  # → True/False

三段:
  code    — git HEAD (8-char) + 未提交 diff 行数的短 hash
  config  — providers.yaml + settings.yaml 文件路径列表的 hash
  data    — 关键 state 摘要 (checkpoint 数 / agent 数 / token 签发数) 的 hash

设计原则:
  - data 范围保守 (不过宽防恒 stale) — 只看结构性摘要，不看内容
  - code 改任何 → stale → 警告但不阻塞加载（部分 checkpoint 仍可用）
  - config 改 → 用旧 provider 路径可能执行失败 → stale
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from src.paths import PROJECT_ROOT


def fingerprint() -> str:
    """计算当前环境三段 SHA256 fingerprint。

    Returns: 64-char hex string，或 "" (计算失败时返回空字符串, 不抛异常)。
    """
    try:
        code = _code_hash()
    except Exception:
        code = "00000000"
    try:
        config = _config_hash()
    except Exception:
        config = "00000000"
    try:
        data = _data_hash()
    except Exception:
        data = "00000000"
    combined = f"{code}:{config}:{data}"
    return hashlib.sha256(combined.encode()).hexdigest()


def check_stale(saved_fp: str) -> bool:
    """检测 checkpoint 是否 stale (环境已变, 回放可能偏离)。

    Returns: True=stale (fingerprint 变 → 当前环境与保存时不同),
             False=fresh (fingerprint 相同)
    """
    if not saved_fp:
        return True  # 无 fingerprint → 视为 stale
    try:
        current = fingerprint()
    except Exception:
        return True
    return not current or current != saved_fp


# ── 三段子 hash ──────────────────────────────────────────

def _code_hash() -> str:
    """Git HEAD (8 char) + 未提交 diff 行数 → 16 char hex"""
    try:
        head = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short=8", "HEAD"],
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        head = "no_git"
    try:
        diff = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "diff", "--stat"],
            stderr=subprocess.DEVNULL, text=True)
        lines = len(diff.strip().splitlines()) if diff.strip() else 0
    except Exception:
        lines = -1
    raw = f"{head}:diff_{lines}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _config_hash() -> str:
    """providers.yaml + settings.yaml 文件内容 md5 → 16 char hex。

    P11-3 (2026-08-06 P3): 曾只看行数 — 改 API key/provider → 行数不变但行为大变
    → fingerprint 不变 → stale 漏检。现取文件内容字节 md5。
    """
    files = [
        PROJECT_ROOT / "config/providers.yaml",
        PROJECT_ROOT / "config/settings.yaml",
    ]
    parts = []
    for f in files:
        if f.exists():
            try:
                content_hash = hashlib.md5(f.read_bytes()).hexdigest()[:8]
                parts.append(f"{f.name}:{content_hash}")
            except Exception:
                parts.append(f"{f.name}:err")
        else:
            parts.append(f"{f.name}:missing")
    raw = ";".join(parts)
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _data_hash() -> str:
    """关键 state 摘要 — agent 注册表大小 + 项目数。

    P11-2 (2026-08-06 审查修): 曾含 checkpoint 文件数 — 每存一个变更 → fingerprint 全翻
    → 所有旧 checkpoint 恒 stale → stale 检测无意义。现只取不随 checkpoint 变动的指标。
    """
    parts = []
    # agent 注册表数据库大小
    db = PROJECT_ROOT / "state/agent_registry.db"
    if db.exists():
        try:
            n = db.stat().st_size
            parts.append(f"reg:{n}")
        except Exception:
            parts.append("reg:err")
    else:
        parts.append("reg:missing")
    # 项目数
    proj = PROJECT_ROOT / "state/projects/ingested.jsonl"
    if proj.exists():
        try:
            n = len(proj.read_text(encoding="utf-8").strip().splitlines())
            parts.append(f"proj:{n}")
        except Exception:
            parts.append("proj:err")
    else:
        parts.append("proj:missing")
    raw = ";".join(parts)
    return hashlib.md5(raw.encode()).hexdigest()[:16]
