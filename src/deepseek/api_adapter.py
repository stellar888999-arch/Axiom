"""
D1 — DeepSeek API Adapter

基于 Reasonix 源码 internal/provider/openai/openai.go:484-601 的协议修正逻辑:
1. reasoning_content 回传 — assistant tool_calls 缺失此字段 → DeepSeek 直接 400
2. thinking.type 显式声明 — DeepSeek 用 thinking.type 非 OpenAI 的 reasoning_effort
3. reasoning_effort 映射 — 只接受 high/max
4. Tool-Call Pairing 清洗 — 孤立的 tool_calls 无 tool result → 400
5. Stream 重连 — 在首个 token 输出前，连接断开可重试（cache 命中几乎免费）
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from src.model_adapter.base import (
    AdapterRegistry,
    ModelAdapter,
    ModelMessage,
    ModelProvider,
    ModelResponse,
    RetryConfig,
    ToolSchema,
)
from .model_capabilities import (
    DeepSeekModel,
    ModelCapabilities,
    get_model_capabilities,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class DeepSeekConfig:
    """DeepSeek Provider 配置"""
    api_key: str = ""
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-pro"
    max_retries: int = 3
    request_timeout: float = 120.0        # 模型可能长时间思考
    stream_idle_timeout: float = 120.0    # SSE 流无数据视为断连
    max_stream_reconnects: int = 3         # 流重连次数（首 token 前）
    reasoning_effort: str | None = None


# ═══════════════════════════════════════════════════════════════
# 请求/响应模型
# ═══════════════════════════════════════════════════════════════

@dataclass
class _ThinkingMode:
    type: str  # "enabled" | "disabled"

    def to_dict(self) -> dict:
        return {"type": self.type}


# ═══════════════════════════════════════════════════════════════
# DeepSeek Adapter
# ═══════════════════════════════════════════════════════════════

class DeepSeekAdapter(ModelAdapter):
    """DeepSeek API 适配器 — 协议修正 + Prefix Cache 感知

    使用方式:
        adapter = DeepSeekAdapter(config)
        AdapterRegistry.register(adapter)

    协议修正全部在 _build_request() 中完成，调用方无需关心 DeepSeek 特殊规则。
    """

    provider = ModelProvider.DEEPSEEK

    def __init__(
        self,
        config: DeepSeekConfig | None = None,
        retry_config: RetryConfig | None = None,
    ):
        self.config = config or DeepSeekConfig()
        self.model_name = self.config.model
        self.retry_config = retry_config or RetryConfig(max_retries=self.config.max_retries)
        self._capabilities = get_model_capabilities(self.model_name)
        self._authed = False  # 是否已有成功请求（用于 auth 重试判断）
        self._http = None      # httpx.AsyncClient (lazy init)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    # ═══════════════════════════════════════════════════════
    # 核心: 请求构建 — 所有 DeepSeek 协议修正在此
    # ═══════════════════════════════════════════════════════

    def _build_request_body(
        self,
        messages: list[ModelMessage],
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: str | None = None,
    ) -> dict:
        """构建 DeepSeek API 请求体。

        协议修正（对应 Reasonix buildRequest）:
        1. Tool-Call Pairing 清洗 — 移除尾部孤立的 tool_calls
        2. reasoning_content 回传 — assistant tool_calls 携带 reasoning_content
        3. thinking.type — DeepSeek CoT 开关
        4. reasoning_effort — 只发 high/max

        model: 运行时覆盖模型 → 能力 (thinking/reasoning) 按该模型重新解析。

          (service 默认 flash) → 即使 model=deepseek-v4-pro 也 thinking:disabled →
          pro 永不思考, reasoning_content 恒空。现按实际调用模型解析。
        """
        requested_model = model or self.model_name
        if (requested_model in {"deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}
                and urlsplit(self.config.base_url).hostname == "api.deepseek.com"):
            requested_model = DeepSeekModel.V4_FLASH.value
        caps = get_model_capabilities(requested_model) if model else self._capabilities

        # Step 1: 清洗孤立的 tool_calls（没有对应 tool result）
        cleaned = _sanitize_tool_pairing(messages)

        # Step 2: 构建消息列表（DeepSeek API 格式）
        api_messages = []
        for msg in cleaned:
            entry: dict[str, Any] = {"role": msg.role}

            # ── reasoning_content 回传 ──
            # 规则: assistant + has tool_calls + (model requires it OR has reasoning)
            if msg.role == "assistant" and self.config.reasoning_effort and tools:
                entry["reasoning_content"] = msg.reasoning_content or ""
            elif msg.role == "assistant" and msg.tool_calls:
                if caps.requires_tool_call_reasoning:
                    # Pro/Reasoner/R1: 必须回传，即使空字符串
                    # Reasonix openai.go:532-535
                    reasoning = getattr(msg, "reasoning_content", "") or ""
                    entry["reasoning_content"] = reasoning
                elif getattr(msg, "reasoning_content", ""):
                    # Flash 不需要，但有就保留（不影响 cache）
                    entry["reasoning_content"] = msg.reasoning_content  # type: ignore

            # ── content ──
            if msg.content:
                entry["content"] = msg.content

            # ── tool_calls ──
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                            if isinstance(tc.get("arguments"), dict)
                            else tc.get("arguments", "{}"),
                        },
                    }
                    for tc in msg.tool_calls
                ]

            # ── tool call result ──
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id

            # ── name (tool role) ──
            if hasattr(msg, "name") and msg.name:
                entry["name"] = msg.name

            api_messages.append(entry)

        # Step 3: 构建 tools 数组
        api_tools = None
        if tools:
            api_tools = []
            for t in tools:
                # 兼容对象 (ToolSchema, 评审/旧路径) 与 dict (v2.0 AgentLoop _build_tools)
                if isinstance(t, dict):
                    t_name = t.get("name", "")
                    t_desc = t.get("description", "")
                    t_params = t.get("parameters") or {"type": "object", "properties": {}}
                else:
                    t_name = getattr(t, "name", "")
                    t_desc = getattr(t, "description", "")
                    t_params = getattr(t, "parameters", None) or {"type": "object", "properties": {}}
                api_tools.append({
                    "type": "function",
                    "function": {
                        "name": t_name,
                        "description": t_desc,
                        "parameters": t_params,
                    },
                })

        # Step 4: 构建完整请求体
        body: dict[str, Any] = {
            "model": requested_model,
            "messages": api_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if api_tools:
            body["tools"] = api_tools

        if temperature > 0:
            body["temperature"] = temperature

        if max_tokens > 0:
            body["max_tokens"] = max_tokens

        # ── thinking.type + reasoning_effort ──
        if self.config.reasoning_effort:
            body["thinking"] = {"type": "enabled"}
            body["reasoning_effort"] = self.config.reasoning_effort
        elif caps.thinking_supported:
            body["thinking"] = {"type": caps.thinking_default}
        else:
            body["thinking"] = {"type": "disabled"}

        if not self.config.reasoning_effort and caps.supported_efforts:
            # DeepSeek 只接受 high/max
            body["reasoning_effort"] = "high"

        return body

    # ═══════════════════════════════════════════════════════
    # ModelAdapter 接口实现
    # ═══════════════════════════════════════════════════════

    def chat(
        self,
        messages: list[ModelMessage],
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: str | None = None,
    ) -> ModelResponse:
        """同步调用 DeepSeek API（内部用流式收集完整响应）


        """
        import urllib.request
        import urllib.error

        body = self._build_request_body(messages, tools, temperature, max_tokens,
                                        model=model)
        # 同步模式 — 取消流式
        body["stream"] = False
        del body["stream_options"]

        req_data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"

        http_req = urllib.request.Request(
            url,
            data=req_data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
                "Accept": "application/json",

                #   带浏览器 UA (同 tools/impl 反爬策略)
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            },
            method="POST",
        )

        # S7 (2026-08-05): 非流式调用 429/5xx 重试 — 曾 429 直接 RuntimeError → 评审整轮回退确定性
        # P2 (2026-08-14): 统一指数退避 (0.5s×2^n 上限 10s ±10% jitter, Retry-After 优先)
        from .retry import backoff_delay, is_retryable, parse_retry_after
        resp_data = None
        for attempt in range(self.config.max_retries + 1):
            try:
                with urllib.request.urlopen(http_req, timeout=self.config.request_timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                error_body = e.read().decode("utf-8") if e.fp else ""
                if is_retryable(e.code) and attempt < self.config.max_retries:
                    delay = backoff_delay(attempt, retry_after=parse_retry_after(e.headers))
                    logger.warning("DeepSeek HTTP %s, 退避 %.1fs 后重试 (attempt %d)", e.code, delay, attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"DeepSeek API error {e.code}: {error_body[:500]}"
                ) from e
        if resp_data is None:
            raise RuntimeError("DeepSeek API 重试后仍无响应")

        self._authed = True
        choice = resp_data["choices"][0]
        msg = choice["message"]

        return ModelResponse(
            content=msg.get("content") or "",
            tool_calls=_normalize_tool_calls(msg.get("tool_calls")),
            usage=resp_data.get("usage"),
            model=resp_data.get("model", self.model_name),
            finish_reason=choice.get("finish_reason", "stop"),
            reasoning_content=msg.get("reasoning_content") or None,
            reasoning_effort=resp_data.get("reasoning_effort"),
        )

    def chat_stream(
        self,
        messages: list[ModelMessage],
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: str | None = None,
    ):
        """流式调用 DeepSeek API（生成器）。

        model: 覆盖配置模型（同 chat — D7 流式路径也支持评审员档位/实例锁定模型）。

        支持流重连（Reasonix openai.go:438-468）:
        - 连接断开 + 尚未输出任何 token → 重试（cache 命中，几乎免费）
        - 已输出 token 后断开 → 不重试（会重复输出）
        """
        import urllib.request
        import urllib.error

        body = self._build_request_body(messages, tools, temperature, max_tokens,
                                        model=model)
        req_data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"

        for attempt in range(self.config.max_stream_reconnects + 1):
            emitted_any = False

            http_req = urllib.request.Request(
                url,
                data=req_data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Accept": "text/event-stream",

                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                },
                method="POST",
            )

            try:
                with urllib.request.urlopen(http_req, timeout=self.config.stream_idle_timeout) as resp:
                    for line in resp:
                        line_str = line.decode("utf-8").strip()
                        if not line_str.startswith("data: "):
                            continue
                        data_str = line_str[6:]
                        if data_str == "[DONE]":
                            return
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        emitted_any = True
                        yield chunk

                        # usage 信息在最后一个 chunk
                        if chunk.get("usage"):
                            self._authed = True

                # 正常结束
                return

            except urllib.error.HTTPError as e:
                # S7 (2026-08-05): HTTP 错误单列 — 429 限流 / 5xx 瞬态可重试, 其他 4xx 直接失败
                # P2 (2026-08-14): 统一指数退避 + Retry-After 优先
                from .retry import backoff_delay, is_retryable, parse_retry_after
                if emitted_any:
                    raise RuntimeError(
                        f"DeepSeek stream interrupted after emitting tokens (cannot replay): {e}"
                    ) from e
                if attempt >= self.config.max_stream_reconnects:
                    raise RuntimeError(
                        f"DeepSeek stream failed after {attempt + 1} attempts: {e}"
                    ) from e
                if is_retryable(e.code):
                    delay = backoff_delay(attempt, retry_after=parse_retry_after(e.headers))
                    logger.warning("DeepSeek stream HTTP %s, 退避 %.1fs 后重连 (attempt %d)", e.code, delay, attempt)
                    time.sleep(delay)
                else:
                    raise RuntimeError(f"DeepSeek stream HTTP {e.code}: {e}") from e

            except (urllib.error.URLError, OSError, ConnectionError) as e:
                from .retry import backoff_delay
                if emitted_any:
                    raise RuntimeError(
                        f"DeepSeek stream interrupted after emitting tokens (cannot replay): {e}"
                    ) from e
                if attempt >= self.config.max_stream_reconnects:
                    raise RuntimeError(
                        f"DeepSeek stream failed after {attempt + 1} attempts: {e}"
                    ) from e
                # 重连: 统一指数退避后重试相同的请求体
                delay = backoff_delay(attempt)
                logger.warning("DeepSeek stream 连接错误, 退避 %.1fs 后重连 (attempt %d)", delay, attempt)
                time.sleep(delay)

    def count_tokens(self, messages: list[ModelMessage]) -> int:
        """粗略 token 估算（~4 chars/token，同 Reasonix cache_shape.go:99-105）"""
        total = 0
        for msg in messages:
            content = msg.content
            if isinstance(content, str):
                total += len(content) // 4
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        total += len(part["text"]) // 4
        return max(1, total)


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def _normalize_tool_calls(tool_calls: list[dict] | None) -> list[dict] | None:
    """把 API 原始 tool_calls 格式归一化为扁平格式。

    DeepSeek API 返回嵌套格式:
        [{"id", "type", "function": {"name", "arguments"}}]
    而 _build_request_body 回传时要求扁平格式:
        [{"id", "type", "name", "arguments"}]

    chat() 直接返回 msg["tool_calls"] (嵌套格式) → 第二次请求回传时
    `tc["name"]` KeyError。在响应路径统一归一化，保证 round-trip 一致。
    """
    if not tool_calls:
        return tool_calls
    normalized = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        normalized.append({
            "id": tc.get("id", ""),
            "type": tc.get("type", "function"),
            "name": fn.get("name", tc.get("name", "")),
            "arguments": fn.get("arguments", tc.get("arguments", "{}")),
        })
    return normalized


def _sanitize_tool_pairing(messages: list[ModelMessage]) -> list[ModelMessage]:
    """清洗孤立的 tool_calls — 移除尾部没有对应 tool result 的 assistant tool_calls。

    DeepSeek 校验规则:
    assistant(tool_calls) 后面 must be followed by tool messages
    孤立的 tool_calls → 400 "must be followed by tool messages …"

    Reasonix: provider.SanitizeToolPairing (openai.go:488)
    """
    if not messages:
        return messages

    # 从尾部扫描: 找到最后一个 assistant 消息
    # 如果它有 tool_calls，检查后面是否有 tool result
    result = list(messages)
    # 构建 tool_call_id → tool result 映射
    tool_result_ids: set[str] = set()
    for msg in messages:
        if msg.role == "tool" and msg.tool_call_id:
            tool_result_ids.add(msg.tool_call_id)

    # 从尾部修剪: 移除孤立的 assistant(tool_calls)
    trimmed = []
    pending_assistant: ModelMessage | None = None
    for msg in reversed(result):
        if pending_assistant is not None:
            if msg.role == "tool" and msg.tool_call_id:
                # 前面有 tool result → assistant 的 tool_calls 被满足
                trimmed.insert(0, pending_assistant)
                pending_assistant = None
            else:
                # assistant 的 tool_calls 没有对应的 tool result → 丢弃（包括它自身）
                pending_assistant = None
        if msg.role == "assistant" and msg.tool_calls:
            # 检查 tool_calls 是否都有对应的 tool result
            all_have_result = all(
                tc.get("id") in tool_result_ids for tc in msg.tool_calls
            )
            if all_have_result:
                trimmed.insert(0, msg)
            else:
                # 有一部分 tool call 没有 result → 最后一个 assistant 可能有孤立的
                # 简化处理: 推迟判断
                pending_assistant = msg
                continue
        else:
            if pending_assistant is not None:
                pending_assistant = None
            trimmed.insert(0, msg)

    return trimmed


# ═══════════════════════════════════════════════════════════════
# 自动注册
# ═══════════════════════════════════════════════════════════════

def create_deepseek_adapter(
    api_key: str = "",
    model: str = "deepseek-v4-pro",
    provider_id: str | None = None,
    **kwargs,
) -> DeepSeekAdapter:
    """工厂函数: 创建并注册 DeepSeek Adapter


      - provider_id 指定 → 用该 provider 的 api_key/base_url/default_model (逐 agent 覆盖)
      - 否则读当前**激活 provider** → 替代固定 DEEPSEEK_API_KEY env + 默认 base_url
      未配置 provider store → fallback 到 env + 默认 (行为不变)。
    """
    import os

    # .env 兜底加载 (git-ignored，key 不进代码/不进 git)
    from src.env_loader import load_env

    load_env()

    base_url = ""
    # 读 provider (指定 id 优先, 否则激活; 存在才用)
    try:
        from src.server.provider_store import ProviderStore
        store = ProviderStore()
        prov = store.get(provider_id) if provider_id else store.active()
        if prov and prov.get("api_key"):
            api_key = api_key or prov["api_key"]
            base_url = prov.get("base_url", "")
            if not model or model == "deepseek-v4-pro":
                model = prov.get("default_model") or model
    except Exception:
        pass  # provider store 不可用 → fallback env/默认

    if not api_key:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")

    config = DeepSeekConfig(
        api_key=api_key,
        model=model,
        base_url=base_url if base_url else "https://api.deepseek.com",
        **kwargs,
    )
    adapter = DeepSeekAdapter(config)
    AdapterRegistry.register(adapter)
    return adapter
