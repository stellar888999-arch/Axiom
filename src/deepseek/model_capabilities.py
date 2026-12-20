"""
D3 — DeepSeek Model Capabilities 矩阵

定义 DeepSeek 各模型的能力差异，驱动 API Adapter 的行为。
数据来源: Reasonix 源码 internal/provider/openai/openai.go:279-291

三条核心规则（不遵守直接 400）:
1. Pro/Reasoner 模型的 assistant tool_calls MUST 附带 reasoning_content
2. Flash 模型不要求 tool-call reasoning
3. DeepSeek 只接受 reasoning_effort = "high" | "max"，不支持 low/medium
"""

from dataclasses import dataclass
from enum import Enum


class DeepSeekModel(Enum):
    """DeepSeek 模型标识"""
    V4_FLASH = "deepseek-flash"
    V4_PRO = "deepseek-v4-pro"
    REASONER = "deepseek-reasoner"
    R1 = "deepseek-r1"


@dataclass(frozen=True)
class ModelCapabilities:
    """单个 DeepSeek 模型的完整能力描述"""

    model: DeepSeekModel
    display_name: str

    # ── thinking / reasoning ──
    thinking_supported: bool           # 是否支持 thinking.type=enabled
    thinking_default: str              # "enabled" | "disabled"
    requires_tool_call_reasoning: bool # assistant tool_calls 是否 MUST 回传 reasoning_content
    warn_missing_reasoning: bool       # 缺失时是否 warn（Reasonix openai.go:275-278）

    # ── reasoning_effort ──
    supported_efforts: tuple[str, ...] # 支持的 reasoning_effort 值

    # ── 上下文 ──
    context_window: int                # token 上限
    max_output_tokens: int             # 单次输出上限

    # ── 定价 (USD / 1M tokens) ──
    input_price: float
    output_price: float
    cache_hit_price: float             # prefix cache 命中价


# ═══════════════════════════════════════════════════════════════
# 能力矩阵 — 来自 Reasonix 源码分析
# ═══════════════════════════════════════════════════════════════

CAPABILITIES: dict[DeepSeekModel, ModelCapabilities] = {
    DeepSeekModel.V4_FLASH: ModelCapabilities(
        model=DeepSeekModel.V4_FLASH,
        display_name="DeepSeek V4.1 Flash",
        thinking_supported=False,
        thinking_default="disabled",
        requires_tool_call_reasoning=False,    # Flash 不需要回传
        warn_missing_reasoning=False,
        supported_efforts=(),                   # 不支持 reasoning_effort
        context_window=1_000_000,
        max_output_tokens=8_192,
        input_price=0.14,
        output_price=0.28,
        cache_hit_price=0.014,
    ),
    DeepSeekModel.V4_PRO: ModelCapabilities(
        model=DeepSeekModel.V4_PRO,
        display_name="DeepSeek V4 Pro",
        thinking_supported=True,
        thinking_default="enabled",
        requires_tool_call_reasoning=True,     # ⚠️ MUST 回传 reasoning_content
        warn_missing_reasoning=True,           # 缺失时 warn（可能是网关丢弃）
        supported_efforts=("high", "max"),     # 只接受 high/max
        context_window=1_000_000,
        max_output_tokens=8_192,
        input_price=0.435,
        output_price=0.87,
        cache_hit_price=0.044,
    ),
    DeepSeekModel.REASONER: ModelCapabilities(
        model=DeepSeekModel.REASONER,
        display_name="DeepSeek Reasoner",
        thinking_supported=True,
        thinking_default="enabled",
        requires_tool_call_reasoning=True,     # ⚠️ MUST 回传 reasoning_content
        warn_missing_reasoning=True,
        supported_efforts=("high", "max"),
        context_window=1_000_000,
        max_output_tokens=8_192,
        input_price=0.55,
        output_price=2.19,
        cache_hit_price=0.055,
    ),
    DeepSeekModel.R1: ModelCapabilities(
        model=DeepSeekModel.R1,
        display_name="DeepSeek R1",
        thinking_supported=True,
        thinking_default="enabled",
        requires_tool_call_reasoning=True,     # R1 的 reasoning 是其核心
        warn_missing_reasoning=True,
        supported_efforts=("high", "max"),
        context_window=1_000_000,
        max_output_tokens=8_192,
        input_price=0.55,
        output_price=2.19,
        cache_hit_price=0.055,
    ),
}


def get_model_capabilities(model_name: str) -> ModelCapabilities:
    """根据模型名查找能力表。

    匹配规则（与 Reasonix openai.go:279-291 一致）:
    - 包含 "flash"  → V4_FLASH
    - 包含 "reasoner" 或 "r1" → REASONER / R1
    - 包含 "pro" 且不含 "flash" → V4_PRO
    - 默认 → V4_FLASH (最安全)
    """
    name = model_name.lower()

    if "flash" in name:
        return CAPABILITIES[DeepSeekModel.V4_FLASH]
    if "reasoner" in name:
        return CAPABILITIES[DeepSeekModel.REASONER]
    if "r1" in name:
        return CAPABILITIES[DeepSeekModel.R1]
    if "pro" in name:
        return CAPABILITIES[DeepSeekModel.V4_PRO]
    # 默认 flash — 最安全，不会因为 missing reasoning_content 400
    return CAPABILITIES[DeepSeekModel.V4_FLASH]


def requires_reasoning_echo(model_name: str) -> bool:
    """快速判断: 此模型的 assistant tool_calls 是否需要 reasoning_content 回传"""
    return get_model_capabilities(model_name).requires_tool_call_reasoning
