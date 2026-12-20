"""
R3 — Truncation: JSON 截断检测 + 修复


  max_tokens 在 tool_call JSON 中间截断 → 不完整的 tool_call。
  DeepSeek 推理模型把大部分 tokens 吃在 reasoning 里，输出空间不足更容易截断。

机制:
  1. 硬信号检测: finish_reason == "length" → 确认截断
  2. JSON 完整性检测: 括号/引号平衡 → 定位截断点
  3. 轻量修复: 补缺失的 } ] " (可修复截断 < 20% 的情况)
  4. Continuation: 修复不了的 → 构造 "continue" 请求让模型续写

挂载点: Model Adapter 输出端 (热路径)


  - finish_reason == "length" → 硬信号
  - reasoning_tokens 很大 (实测 294/500) → 预留不足
  - max_tokens 建议: 期望输出长度 × 3~4
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════

class TruncationSeverity(Enum):
    """截断严重程度"""
    NONE = "none"           # 完整，无截断
    LIGHT = "light"         # 缺少 1-3 个尾字符 (} ] ")
    MODERATE = "moderate"   # 缺少 1-2 个键值对
    SEVERE = "severe"       # 缺少 >50% 结构，不可自动修复


@dataclass
class TruncationResult:
    """截断检测 + 修复结果"""
    severity: TruncationSeverity
    is_truncated: bool
    fixed_json: str | None = None        # 修复后的 JSON（如果能修）
    fixed_args: dict | None = None       # 修复后解析出的 args
    missing_parts: list[str] = field(default_factory=list)  # 人类可读的缺失描述
    needs_continuation: bool = False     # 是否需要模型续写
    finish_reason_signal: str = ""       # API 返回的 finish_reason
    completion_pct: float = 1.0          # 完整度估计 (0.0 ~ 1.0)


# ═══════════════════════════════════════════════════════════════
# Truncation Fixer
# ═══════════════════════════════════════════════════════════════

class TruncationFixer:
    """JSON 截断检测 + 修复器。

    使用方式:
        result = TruncationFixer.detect(json_str, finish_reason="length")
        if result.is_truncated and result.fixed_args:
            # 使用修复后的参数
            args = result.fixed_args
        elif result.needs_continuation:
            # 需要 continuation — 通知 Controller 发起续写
            prompt = TruncationFixer.build_continuation_request(result)
    """

    # ── 截断检测配置 ────────────────────────────────────
    MAX_LIGHT_MISSING_CHARS = 3       # 缺 ≤3 字符 → light
    MAX_MODERATE_MISSING_KEYS = 2     # 缺 ≤2 键值对 → moderate
    MODERATE_COMPLETION_THRESHOLD = 0.70  # 完整度 < 70% → moderate

    @classmethod
    def detect(
        cls,
        json_str: str,
        finish_reason: str = "stop",
        reasoning_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> TruncationResult:
        """检测 JSON 是否被截断 + 严重程度。

        Args:
            json_str: 待检测的 JSON 字符串（通常是 tool_call.arguments）
            finish_reason: API 返回的 finish_reason ("stop" | "length" | ...)
            reasoning_tokens: usage.completion_tokens_details.reasoning_tokens
            completion_tokens: usage.completion_tokens

        Returns:
            TruncationResult with severity + repair attempt
        """
        result = TruncationResult(
            severity=TruncationSeverity.NONE,
            is_truncated=False,
            finish_reason_signal=finish_reason,
        )

        if not json_str or not json_str.strip():
            return result

        json_str = json_str.strip()

        # ── 信号 1: finish_reason 硬信号 ──
        hard_signal = finish_reason == "length"

        # ── 信号 2: reasoning_tokens 占比过大 → 输出空间不足 ──
        reasoning_pressure = False
        if reasoning_tokens > 0 and completion_tokens > 0:
            reasoning_ratio = reasoning_tokens / max(completion_tokens, 1)
            if reasoning_ratio > 2.0:  # 推理 tokens 是输出的 2x+
                reasoning_pressure = True

        # ── 信号 3: JSON 完整性检查 ──
        brace_balance = cls._check_brace_balance(json_str)
        quote_balanced = cls._check_quote_balance(json_str)
        ends_abruptly = cls._ends_abruptly(json_str)

        is_complete = brace_balance["balanced"] and quote_balanced and not ends_abruptly

        if is_complete and not hard_signal:
            result.completion_pct = 1.0
            try:
                result.fixed_args = json.loads(json_str)
            except json.JSONDecodeError:
                pass
            return result

        if not is_complete or hard_signal:
            result.is_truncated = True

            # 尝试修复
            repaired = cls._repair_braces(json_str, brace_balance)
            missing_chars = len(repaired) - len(json_str)

            # 计算完整度
            expected_closing = brace_balance.get("total_opens", 0)
            actual_closing = brace_balance.get("total_closes", 0)
            if expected_closing > 0:
                result.completion_pct = min(1.0, actual_closing / expected_closing)
            else:
                result.completion_pct = 1.0

            result.fixed_json = repaired
            try:
                result.fixed_args = json.loads(repaired)
            except json.JSONDecodeError:
                result.fixed_args = None

            # 严重程度判定（修复成功优先）
            repairable = result.fixed_args is not None
            if missing_chars <= cls.MAX_LIGHT_MISSING_CHARS and repairable:
                result.severity = TruncationSeverity.LIGHT
            elif repairable and result.completion_pct >= cls.MODERATE_COMPLETION_THRESHOLD:
                result.severity = TruncationSeverity.MODERATE
            elif repairable:
                result.severity = TruncationSeverity.MODERATE
            else:
                result.severity = TruncationSeverity.SEVERE

            if result.fixed_args is None:
                result.needs_continuation = True
                result.missing_parts = cls._describe_missing(json_str, brace_balance)

            if result.severity == TruncationSeverity.SEVERE:
                result.needs_continuation = True

        return result

    @classmethod
    def _check_brace_balance(cls, json_str: str) -> dict:
        """检查括号平衡 — 支持嵌套深度追踪。

        Returns:
            {
                "balanced": bool,
                "unclosed_braces": int,     # 未闭合 {
                "unclosed_brackets": int,   # 未闭合 [
                "total_opens": int,         # 总开括号数
                "total_closes": int,        # 总闭括号数
                "stack": list[str],         # 括号栈
            }
        """
        stack: list[str] = []  # 追踪未闭合的括号类型
        unclosed_braces = 0
        unclosed_brackets = 0
        total_opens = 0
        total_closes = 0
        in_string = False
        escape_next = False

        for ch in json_str:
            if escape_next:
                escape_next = False
                continue
            if ch == '\\':
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue

            if ch == '{':
                stack.append('}')
                total_opens += 1
            elif ch == '[':
                stack.append(']')
                total_opens += 1
            elif ch == '}':
                total_closes += 1
                if stack and stack[-1] == '}':
                    stack.pop()
                else:
                    unclosed_braces -= 1  # 多余的闭括号
            elif ch == ']':
                total_closes += 1
                if stack and stack[-1] == ']':
                    stack.pop()
                else:
                    unclosed_brackets -= 1

        # 栈中剩余的未闭合括号
        for remaining in stack:
            if remaining == '}':
                unclosed_braces += 1
            elif remaining == ']':
                unclosed_brackets += 1

        return {
            "balanced": len(stack) == 0,
            "unclosed_braces": unclosed_braces,
            "unclosed_brackets": unclosed_brackets,
            "total_opens": total_opens,
            "total_closes": total_closes,
            "stack": stack,
        }

    @classmethod
    def _check_quote_balance(cls, json_str: str) -> bool:
        """检查双引号是否成对"""
        in_string = False
        escape_next = False
        for ch in json_str:
            if escape_next:
                escape_next = False
                continue
            if ch == '\\':
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
        return not in_string  # True = 平衡

    @classmethod
    def _ends_abruptly(cls, json_str: str) -> bool:
        """检查是否在不该结束的地方结束。

        合法结尾: } ] " 或数字/布尔/空格的合法终止
        不合法结尾: 在字符串值中间、在 key 的冒号后面空白
        """
        stripped = json_str.rstrip()
        if not stripped:
            return False

        # 合法结尾字符
        legal_ends = {'}', ']', '"'}
        if stripped[-1] in legal_ends:
            return False

        # 检查是否在值中间结束
        # e.g. "key": "val  ← 截断在字符串中间
        last_colon = stripped.rfind(':')
        if last_colon > 0:
            after_colon = stripped[last_colon + 1:].strip()
            if after_colon.startswith('"') and not after_colon.endswith('"'):
                return True
            # e.g. "key": 123  ← 数字完整，不算截断
            if after_colon and after_colon[-1] in '0123456789':
                return False  # 数字值完整
            # e.g. "key":   ← 冒号后空白
            if not after_colon:
                return True

        return False

    @classmethod
    def _repair_braces(cls, json_str: str, balance: dict) -> str:
        """尝试补全缺失的括号和引号。

        策略:
        1. 如果非闭合引号 → 补 "
        2. 按栈顺序补 ] }
        3. 不做"猜内容"——只补结构字符
        """
        result = json_str.rstrip()

        # Step 1: 补未闭合的字符串
        if not cls._check_quote_balance(result):
            # 检查是否在字符串值中间
            last_quote = result.rfind('"')
            odd_quotes = result.count('"') % 2 != 0
            if odd_quotes:
                result += '"'

        # Step 2: 按栈顺序补括号
        stack = balance.get("stack", [])
        for closer in reversed(stack):
            result += closer

        return result

    @classmethod
    def _describe_missing(cls, json_str: str, balance: dict) -> list[str]:
        """生成人类可读的缺失描述"""
        parts = []
        uc_braces = balance.get("unclosed_braces", 0)
        uc_brackets = balance.get("unclosed_brackets", 0)

        if uc_braces > 0:
            parts.append(f"missing {uc_braces} closing braces '}}'")
        if uc_brackets > 0:
            parts.append(f"missing {uc_brackets} closing brackets ']'")
        if not cls._check_quote_balance(json_str):
            parts.append("unclosed string value")

        if not parts:
            parts.append("truncated at unknown position")

        return parts

    # ═══════════════════════════════════════════════════════
    # Continuation 请求
    # ═══════════════════════════════════════════════════════

    @classmethod
    def build_continuation_request(
        cls,
        result: TruncationResult,
        tool_name: str = "",
    ) -> str:
        """构造 continuation 提示，让模型续写截断的 JSON。

        DeepSeek 的前缀 cache 让 continuation 几乎免费
        （前序 tokens 都命中 cache）。
        """
        missing_desc = "; ".join(result.missing_parts) if result.missing_parts else "truncation"

        prompt_parts = [
            f"The previous tool call to `{tool_name}` was truncated due to max_tokens limit.",
            f"Truncation: {missing_desc}.",
            f"Completion: {result.completion_pct:.0%} of JSON structure present.",
        ]

        if result.fixed_json:
            prompt_parts.append(f"Partial JSON received:\n```json\n{result.fixed_json}\n```")
            prompt_parts.append("Please complete the JSON by providing only the missing arguments.")

        prompt_parts.append("Respond with ONLY the completed JSON, no other text.")

        return "\n".join(prompt_parts)

    @classmethod
    def build_continuation_message(
        cls,
        result: TruncationResult,
        tool_name: str = "",
    ) -> str:
        """构造发给模型的 continuation user message。

        与 build_continuation_request 相同逻辑，但格式化为 user message。
        """
        return cls.build_continuation_request(result, tool_name)

    # ═══════════════════════════════════════════════════════
    # 辅助: 从原始 text 提取 tool_call JSON
    # ═══════════════════════════════════════════════════════

    @classmethod
    def extract_tool_call_json(
        cls,
        content: str,
        tool_name: str = "",
    ) -> str | None:
        """从模型原始输出中提取 tool_call arguments JSON。

        处理模型可能包裹在 ```json ... ``` 中的输出。
        """
        if not content:
            return None

        # 尝试 ```json ... ``` 包裹
        code_block = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
        if code_block:
            return code_block.group(1)

        # 尝试裸 JSON
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            return json_match.group(0)

        return None

    @classmethod
    def estimate_reasoning_reserve(
        cls,
        expected_output_tokens: int,
        reasoning_multiplier: float = 3.5,
    ) -> int:
        """估算推理模型需要预留的 max_tokens。


          max_tokens = 期望输出长度 × 3~4
          实测: max_tokens=300 → 输出被吃空; max_tokens=1500 → 正常

        Args:
            expected_output_tokens: 期望的输出 token 数
            reasoning_multiplier: 推理倍数 (默认 3.5)
        """
        return max(expected_output_tokens, int(expected_output_tokens * reasoning_multiplier))
