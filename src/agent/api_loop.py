"""API Tool-Call Loop 引擎 (N5) — 原始 DeepSeek API 逐轮调用 (01_ARCHITECTURE  L0)。

Agent 推理 = 调原始 API → 返回 tool_calls → Interaction Layer 执行 Tool → 回传 result
→ 再调 API → 下一轮 或 final response。Codex CLI 降为工具 (codex_exec), 不参与交互循环。

本引擎是 InteractionLoop (N1) 的 api_engine:
  complete(messages, tools=None) -> ModelResponse
    content: 最终文本 (无 tool_calls 时) | tool_calls: [{id, name, arguments}]

职责:
  - 调 DeepSeekService.complete (含 24 Repair 热路径: R1 Scavenger + R3 Truncation)
  - 模型路由: 按 agent model_hint (pro/flash/reasoner) → 模型 id
  - 43 上下文压缩检测: 每轮结束查 usage, used/limit ≥ 0.8 → 标记 compression_due (N4 处理)
"""

from __future__ import annotations

from typing import Any

from src.deepseek.service import DeepSeekService
from src.model_adapter.base import ModelMessage, ModelResponse
from src.model_adapter.responses import PRO_MODEL

# 26 角色→模型映射 (worker=Flash / main·planner=Pro / 评审允许不同级)
MODEL_HINT_TO_ID: dict[str, str] = {
    "pro": PRO_MODEL,
    "flash": "deepseek-flash",
    "reasoner": "deepseek-v4-reasoner",
}
DEFAULT_MODEL = "deepseek-flash"


def resolve_model(model_hint: str | None, *, model: str | None = None) -> str | None:
    """解析 agent 的模型档位 → 模型 id。显式 model 优先, 未知 hint 返回 None (服务默认)。"""
    if model:
        return model
    if model_hint:
        return MODEL_HINT_TO_ID.get(str(model_hint).lower())
    return None


class ApiLoopEngine:
    """原始 API 调用引擎 — 兼容 InteractionLoop 的 api_engine 接口。

    Args:
        service: DeepSeekService (默认新建, 无 key 时 available()=False)
        model: 固定模型覆盖 (可选; 缺省按 service 配置)
        context_limit: 上下文上限 (R-8: DeepSeek V4 1M, 43 触发条件用)
    """

    def __init__(self, service: DeepSeekService | None = None,
                 model: str | None = None, context_limit: int = 1_000_000,
                 provider_id: str | None = None):

        self.service = service or DeepSeekService(model=model or DEFAULT_MODEL,
                                                  provider_id=provider_id)
        self.model = model
        self.provider_id = provider_id
        self.context_limit = context_limit
        self.last_usage: dict | None = None     # 最近一轮 usage (供 N4/检查点)
        self.compression_due: bool = False       # 43: used/limit ≥ 0.8 → 任务结束后压缩

    def complete(self, messages: list[ModelMessage], tools: list[dict] | None = None,
                 model: str | None = None,
                 on_chunk: callable = None,
                 on_reasoning: callable = None) -> ModelResponse:
        """单轮调用 (含 Repair 热路径 + 压缩检测)。

        on_chunk(text): 提供时使用流式 API，边收边推 delta（D7 SSE delta）。

          (工作区思维链真流式, 参照 DSH reasoning-delta; 曾只在响应结束时取完整文本)。
        """
        resp = self.service.complete(messages, tools=tools,
                                     model=resolve_model(None, model=model) or self.model,
                                     on_chunk=on_chunk, on_reasoning=on_reasoning)
        self.last_usage = resp.usage
        self._check_compression(resp)
        return resp

    def complete_stream(self, messages: list[ModelMessage], tools: list[dict] | None = None,
                        on_chunk: callable = None, model: str | None = None) -> str:
        """D7: 流式调用 + per-chunk 回调 → 返回累积全文。"""
        return self.service.complete_stream(messages, tools=tools, on_chunk=on_chunk,
                                            model=resolve_model(None, model=model) or self.model)

    # ── 43 上下文压缩检测 ─────────────────────────────────

    def _check_compression(self, resp: ModelResponse) -> None:
        """余量检测: usage.prompt_tokens / context_limit ≥ 0.8 → 标记 compression_due。

        触发时机: API loop 每轮结束后 (43: 任务完成后压缩, 绝不打断执行)。
        """
        usage = resp.usage
        if not usage or self.context_limit <= 0:
            return
        used = usage.get("prompt_tokens") or 0
        self.compression_due = used / self.context_limit >= 0.8

    def reset_compression_flag(self) -> None:
        self.compression_due = False

    def compact_if_needed(self, messages: list[ModelMessage],
                           agent_id: str = "", project: str = "",
                           tools: list[dict] | None = None) -> list[ModelMessage] | None:
        """M8: 如果 compression_due → 执行压缩 → 返回替换后的 messages (43 )。

        tools: 主请求的工具列表 — P1 (2026-08-14) 原样传给摘要调用 (复用热请求
        前缀, harness region.ts buildSummarizationInput 模式)。

        Returns: 新 messages (压缩后) 成功, None 不需要压缩 / 压缩失败。
        调用方: AgentLoop.run() 每轮 drain 后若 compression_due → 调用 → 回写 messages。
        """
        if not self.compression_due:
            return None
        try:
            from src.agent.compact import compact_context

            summary = compact_context(
                self.service, messages, agent_id=agent_id, project=project, tools=tools)
            if not summary:
                self.compression_due = False
                return None
            # 构建新 messages: system + 运行时快照 + summary + 最近 10 轮
            def _role(m):
                return getattr(m, "role", "user") if hasattr(m, "role") else m.get("role", "user") if isinstance(m, dict) else "user"

            def _content(m):
                if hasattr(m, "content"):
                    return str(m.content or "")
                if isinstance(m, dict):
                    return str(m.get("content") or "")
                return ""


            #   压缩后整个 system 前缀变化 → 后续所有请求全量 cache miss。改为 user
            #   checkpoint 帧 — system 前缀字节不变, 压缩只替换 user 段 → 压缩后请求
            #   仍命中缓存。

            #   (P0-1 起为 user 消息且在最前) 会被 recent 截掉 → 压缩后 LLM 丢失
            #   agent 目录/项目身份。现显式保留快照 (开头 [Agent 目录]/[项目] user
            #   消息), recent 只取快照之后的尾部, 不重复。
            def _is_snapshot(m):
                c = _content(m)
                return c.startswith("[Agent 目录]") or c.startswith("[项目]")

            sys_msgs = [m for m in messages if _role(m) == "system"]
            snapshot = [m for m in messages if _is_snapshot(m)]
            recent = [m for m in messages
                      if _role(m) != "system" and not _is_snapshot(m)][-10:]
            summary_msg: dict = {"role": "user",
                                 "content": f"## Context Summary (历史已压缩, 本段替代被压缩的旧对话)\n{summary}"}
            new_messages = sys_msgs + snapshot + [summary_msg] + recent
            self.compression_due = False
            return new_messages
        except Exception:
            self.compression_due = False
            return None
