"""


M6 检测 (compress_due = usage/limit >= 0.8 + 任务完成) 后触发真实压缩:
  1. 写 Memory (原始上下文落盘, 防丢)
  2. 调 DeepSeek compact 生成行动摘要
  3. 同会话替换 messages (把旧 context 换成摘要)

使用:
    from src.agent.compact import compact_context
    summary = compact_context(service, messages, agent_id, project)
    if summary:
        messages = [system_prompt] + [summary_msg] + recent_messages[-N:]


   dataclass ModelMessage 当 dict 用 m.get("role") — 两重 TypeError/AttributeError。
   现: 去掉 async, 同步调 service.complete; 消息访问用 getattr。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


#   压缩指令从 system 前移为**最后一条 user 消息** — 摘要调用 = 热请求的字节级
#   前缀扩展 (system+消息原样 + tools 原样 + 尾部指令) → 复用 provider KV 缓存,
#   摘要调用几乎免费 (DSH 决策: 指令放末尾, tools 即使不用也不省略以免尾部错位)。
COMPACT_INSTRUCTION = (
    "You are a context compressor. Given the conversation history above between "
    "a human and AI agents, produce a concise action summary that preserves:\n"
    "1. Key decisions made and why\n"
    "2. Current task state and progress\n"
    "3. Unresolved questions / blockers\n"
    "4. Active agents and their assignments\n"
    "5. Important file paths / code locations mentioned\n\n"
    "Format: plain text, 500-2000 chars. Omit greetings/pleasantries. "
    "This summary will REPLACE the full history to save context space."
)


def compact_context(
    service: Any,
    messages: list[Any],
    agent_id: str = "",
    project: str = "",
    tools: list[dict] | None = None,
) -> str | None:
    """压缩上下文: 调 LLM 生成行动摘要 → 替换旧消息 (43  同会话替换)。

    Args:
        service: DeepSeekService (或兼容 .complete() 接口)
        messages: 当前完整消息历史 (dict 或 ModelMessage)
        agent_id: 触发压缩的 agent (日志用)
        project: 项目名 (Memory 落盘用)
        tools: 主请求的工具列表 — **原样传入** (摘要调用复用热请求前缀, 不省略)

    Returns: 摘要文本 (str) 成功, None 失败。
    失败时调用方保留原 messages + 禁用重试 (防无限压缩消耗)。
    """
    if len(messages) < 10:
        return None  # 消息太少不压缩

    try:
        # Step 1: 写 Memory 兜底 (43: 压缩三步 — 写Memory → compact → 替换)
        _backup_to_memory(messages, agent_id, project)

        # Step 2: 构造 compact prompt — P1: 原样消息 + 尾部指令 (复用前缀)
        compact_messages = _build_compact_prompt(messages)

        # Step 3: 调 LLM 生成摘要 (sync — service.complete 是同步方法)
        resp = service.complete(
            messages=compact_messages,
            max_tokens=2000,
            temperature=0.3,
            tools=tools,  # P1: 原样传 tools — 保持与热请求相同的请求结构
        )
        summary = _extract_summary(resp)
        if summary and len(summary) > 50:
            logger.info("compact: agent=%s 压缩成功, 摘要 %d chars, 原消息 %d 条",
                        agent_id, len(summary), len(messages))
            return summary
        logger.warning("compact: agent=%s 摘要太短/空 (%d chars), 跳过", agent_id, len(summary or ""))
        return None
    except Exception as exc:
        logger.warning("compact: agent=%s 压缩失败: %s", agent_id, exc)
        return None


def _msg_role(m: Any) -> str:
    """M8-2: 兼容 dict 和 dataclass ModelMessage。"""
    if isinstance(m, dict):
        return str(m.get("role", "user"))
    return str(getattr(m, "role", "user"))


def _msg_content(m: Any) -> str:
    if isinstance(m, dict):
        return str(m.get("content", ""))
    return str(getattr(m, "content", ""))


def _build_compact_prompt(messages: list[Any]) -> list[dict[str, Any]]:
    """构造 compact prompt: 原样消息 (system+快照+历史) + 尾部 user 压缩指令。


    独立构造的 prompt 与主请求前缀不同 → 摘要调用全量不命中缓存 (压缩发生在
    used≥80% 时, 全量重算成本高)。现**消息原样透传** (与主请求字节一致),
    指令作为最后一条 user 消息 → 摘要调用 = 热请求前缀扩展 → KV 缓存命中,
    摘要几乎免费 (harness region.ts:488-514 + 2026-07-21 决策 note)。
    """
    history: list[dict[str, Any]] = []
    for m in messages:
        history.append({"role": _msg_role(m), "content": _msg_content(m)})
    history.append({"role": "user", "content": COMPACT_INSTRUCTION})
    return history


def _extract_summary(resp: Any) -> str:
    """从 LLM 响应提取摘要文本。"""
    if isinstance(resp, str):
        return resp.strip()
    if isinstance(resp, dict):
        # DeepSeek API response
        choices = resp.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            return str(msg.get("content", "")).strip()
    # ModelResponse object
    if hasattr(resp, "content"):
        return str(getattr(resp, "content")).strip()
    if hasattr(resp, "text"):
        return str(getattr(resp, "text")).strip()
    return ""


def _backup_to_memory(messages: list[Any],
                      agent_id: str, project: str) -> None:
    """压缩前把原始上下文落 Memory (43: 防丢)。"""
    try:
        from src.server.api_server import MemoryAdapter
        adapter = MemoryAdapter()
        snippet = []
        for m in messages[-20:]:  # 只存最近 20 条
            snippet.append(f"[{_msg_role(m)}] {_msg_content(m)[:500]}")
        entry = {
            "title": f"Context backup: {agent_id} (pre-compact)",
            "content": "\n\n".join(snippet),
            "level": 2,
            "tags": ["compact", "backup", agent_id],
        }
        adapter.add_entry(project=project, entry=entry)
    except Exception:
        pass  # Memory 写失败不阻塞压缩
