"""Agent 持久 Session (2026-08-14, harness session history 模式 Python 版)。

用户拍板: 核心资产 = multiagent 交流机制 (Group) + memory 存储机制;
agent loop 内部 (单 agent 上下文管理) 谁家模式好就用谁的 → 采用 harness
的持久消息列表 (274M token / ~100% 命中的根子: 消息只 append, 永不删除重排)。

设计:
- 存储: `state/sessions/<agent_id 编码>.json` — 每 agent 一个全量快照,
  原子写 (tmp + os.replace, 崩溃不留半写)
- 内容: ModelMessage dict 列表 (role/content/tool_calls/tool_call_id/
  reasoning_content) — **不含 system/目录/项目** (每任务注入的稳定前缀,
  不属会话历史)
- 语义: append-only — 请求 = 前缀 + session 原样 + 新输入 → 字节级稳定 →
  前缀缓存结构性命中 (真实干活场景 99%+); 上下文膨胀由 compact 兜底
  (压缩后 reset 重建)
- 恢复: 文件损坏/缺失 → 空 session (从零开始; 事件库历史仍在前端可见,
  前端不受影响)
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


def _safe_name(agent_id: str) -> str:
    """agent_id → 文件名安全形式 (':' 是 Windows 非法字符 → '_')。"""
    return str(agent_id).replace(":", "_")


class AgentSession:
    """每 agent 一个持久消息列表 (原样 dict, append-only, 原子快照)。"""

    def __init__(self, agent_id: str, session_dir: str | Path):
        self.agent_id = agent_id
        self.path = Path(session_dir) / f"{_safe_name(agent_id)}.json"
        self._lock = threading.RLock()
        self.messages: list[dict] = self._load()

    def _load(self) -> list[dict]:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [m for m in data if isinstance(m, dict) and m.get("role")]
        except Exception:
            logger.warning("session %s 加载失败, 从空开始", self.agent_id, exc_info=True)
        return []

    def append(self, msg: dict) -> None:
        with self._lock:
            self.messages.append(msg)

    def extend(self, msgs: list[dict]) -> None:
        with self._lock:
            self.messages.extend(msgs)

    def reset(self, messages: list[dict] | None = None) -> None:
        """重建 session (compact 后 / 显式清空)。"""
        with self._lock:
            self.messages = list(messages) if messages else []

    def save(self) -> None:
        """原子快照: 写 tmp + os.replace (崩溃不留半写, 读方永远见完整文件)。"""
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(self.messages, ensure_ascii=False),
                               encoding="utf-8")
                tmp.replace(self.path)
            except Exception:
                logger.exception("session %s 保存失败", self.agent_id)

    def total_chars(self) -> int:
        return sum(len(str(m.get("content") or "")) for m in self.messages)

    def to_models(self):
        """session dict 列表 → ModelMessage 对象列表 (请求前缀展开)。"""
        from src.model_adapter.base import ModelMessage

        out = []
        for m in self.messages:
            try:
                out.append(ModelMessage(
                    role=str(m.get("role", "user")),
                    content=m.get("content") or "",
                    tool_call_id=m.get("tool_call_id"),
                    tool_calls=m.get("tool_calls"),
                    reasoning_content=m.get("reasoning_content"),
                ))
            except Exception:
                continue  # 单条损坏跳过 (恢复容错)
        return out
