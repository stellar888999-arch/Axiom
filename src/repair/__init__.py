"""
Repair Pipeline — DeepSeek Tool-Call 自动修复层



R1 — Scavenger: 扫描 reasoning_content 中"想了但没输出"的 tool_call
R2 — Flatten:   深嵌套 schema 自动扁平化 → 点号表示法
R3 — Truncation: JSON 截断检测 + 修复 (补括号 → continuation)
R4 — StormBreaker: 重复调用检测 + 反思注入


  R1, R3 → Model Adapter 输出端 (热路径，零 LLM 成本)
  R2     → Tool Registry schema 生成端 (热路径)
  R4     → Agent Controller 失败检测器 (冷路径，需跨调用历史)
"""

from .scavenger import Scavenger, ScavengedCall
from .flatten import SchemaFlattener, FlattenConfig
from .truncation import TruncationFixer, TruncationResult, TruncationSeverity
from .storm_breaker import StormBreaker, CallRecord, StormSignal

__all__ = [
    "Scavenger",
    "ScavengedCall",
    "SchemaFlattener",
    "FlattenConfig",
    "TruncationFixer",
    "TruncationResult",
    "TruncationSeverity",
    "StormBreaker",
    "CallRecord",
    "StormSignal",
]
