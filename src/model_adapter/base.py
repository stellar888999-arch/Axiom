"""
Model Adapter — 模型抽象层

目标: 模型可替换。统一 Claude / DeepSeek / GPT / Qwen 等不同模型的调用接口。

职责:
- Prompt 适配 (不同模型的 system/user 消息格式)
- Tool Schema 转换 (不同模型的 function calling 格式)
- Context 格式适配 (不同模型的上下文窗口和 token 计算)
- Retry 策略 (rate limit / timeout / 模型不可用)
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class ModelProvider(Enum):
    CLAUDE = "claude"
    DEEPSEEK = "deepseek"
    GPT = "gpt"
    QWEN = "qwen"


@dataclass
class ToolSchema:
    """统一的工具定义，各 adapter 负责转换为对应模型的格式"""

    name: str
    description: str
    parameters: dict  # JSON Schema


@dataclass
class ModelMessage:
    role: str  # system | user | assistant | tool
    content: str | list[dict]
    tool_call_id: str | None = None
    tool_calls: list[dict] | None = None
    reasoning_content: str | None = None  # DeepSeek 推理链（回传保 cache/协议）


@dataclass
class ModelResponse:
    content: str
    tool_calls: list[dict] | None = None
    usage: dict | None = None  # {prompt_tokens, completion_tokens}
    model: str = ""
    finish_reason: str = "stop"
    reasoning_content: str | None = None  # DeepSeek 推理链
    reasoning_effort: str | None = None  # Provider-reported effort, if supplied


@dataclass
class RetryConfig:
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    backoff: float = 2.0


class ModelAdapter(ABC):
    """模型适配器基类 — 所有模型实现必须继承"""

    provider: ModelProvider
    model_name: str
    retry_config: RetryConfig = field(default_factory=RetryConfig)

    @abstractmethod
    def chat(
        self,
        messages: list[ModelMessage],
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> ModelResponse:
        """发送对话请求，返回统一格式的响应"""
        ...

    @abstractmethod
    def count_tokens(self, messages: list[ModelMessage]) -> int:
        """估算消息的 token 数"""
        ...

    def chat_with_retry(self, *args, **kwargs) -> ModelResponse:
        """带重试的 chat 调用"""
        last_error = None
        for attempt in range(self.retry_config.max_retries):
            try:
                return self.chat(*args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.retry_config.max_retries - 1:
                    delay = min(
                        self.retry_config.base_delay * (self.retry_config.backoff**attempt),
                        self.retry_config.max_delay,
                    )
                    time.sleep(delay)
        raise last_error  # type: ignore


# ── Adapter Registry ──────────────────────────────────────────


class AdapterRegistry:
    """管理所有注册的 Model Adapter"""

    _adapters: dict[str, ModelAdapter] = {}

    @classmethod
    def register(cls, adapter: ModelAdapter) -> None:
        cls._adapters[adapter.provider.value] = adapter

    @classmethod
    def get(cls, provider: str) -> ModelAdapter | None:
        return cls._adapters.get(provider)

    @classmethod
    def list_providers(cls) -> list[str]:
        return list(cls._adapters.keys())
