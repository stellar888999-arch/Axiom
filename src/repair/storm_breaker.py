"""
R4 — StormBreaker: 重复调用检测 + 反思注入


  模型以完全相同或高度相似的参数重复调用同一工具 → "Call Storm" 死循环。
  常见于: 工具返回不符合预期 → 模型不断微调参数重试，而非反思方案。

机制:
  1. 文本层: 连续 tool_call 的 name + 参数相似度 > 0.9
  2. 行为层: 同一文件/函数被反复修改，但测试结果没变
  3. 语义层: agent 连续 N 轮提到"我试试 X"但 X 是同一方案的不同变体

检测窗口: 3 个相同调用 / 最近 6 个调用
触发动作: 抑制重复 → 注入反思 turn

挂载点: Agent Controller 失败检测器 (冷路径，需跨调用历史)


"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass
class CallRecord:
    """单次工具调用记录"""
    tool_name: str
    arguments: dict
    timestamp: float = field(default_factory=time.time)
    result_summary: str = ""        # 结果摘要（成功/失败 + 简短描述）
    context_snippet: str = ""       # agent 在进行此调用前的推理文本
    task_id: str = ""               # 关联的 task

    def args_signature(self) -> str:
        """参数的去噪签名 — 忽略不改变语义的值顺序差异。

        用 key:value 排序后拼接 → 用于文本层比对。
        """
        return _normalize_args_signature(self.arguments)

    def args_hash(self) -> str:
        """参数的短哈希 — 用于快速去重"""
        sig = self.args_signature()
        return hashlib.sha256(sig.encode()).hexdigest()[:16]


@dataclass
class StormSignal:
    """Call Storm 检测信号"""
    detected: bool
    level: str = ""                    # "text" | "behavior" | "semantic"
    pattern_description: str = ""     # 人类可读的模式描述
    repeated_calls: list[CallRecord] = field(default_factory=list)
    similarity_score: float = 0.0     # 最高相似度
    suggested_action: str = ""        # 给 Controller 的建议动作


# ═══════════════════════════════════════════════════════════════
# StormBreaker
# ═══════════════════════════════════════════════════════════════

class StormBreaker:
    """重复调用检测器 — 阻止 Call Storm 死循环。

    使用方式:
        breaker = StormBreaker(window_size=6, repeat_threshold=3)

        # 每次工具调用前记录
        breaker.record(CallRecord(tool_name="bash", arguments={...}))

        # 每次工具调用前检查
        signal = breaker.check()
        if signal.detected:
            reflection_prompt = breaker.build_reflection_prompt(signal)
            # 注入 reflection_prompt 到下一轮 user message
    """

    def __init__(
        self,
        window_size: int = 6,           # 滑动窗口大小
        repeat_threshold: int = 3,       # 触发重复检测的最小相同调用数
        similarity_threshold: float = 0.85,  # 文本相似度阈值
        context_window: int = 3,         # 语义层: 检查最近 N 个 context_snippet
    ):
        self.window_size = window_size
        self.repeat_threshold = repeat_threshold
        self.similarity_threshold = similarity_threshold
        self.context_window = context_window

        self._history: list[CallRecord] = []
        self._suppressed_calls: set[str] = set()  # 被抑制的 (tool_name, args_hash) 组合

    # ═══════════════════════════════════════════════════════
    # 记录
    # ═══════════════════════════════════════════════════════

    def record(self, call: CallRecord) -> None:
        """记录一次工具调用"""
        self._history.append(call)
        # 保持滑动窗口
        if len(self._history) > self.window_size * 2:
            self._history = self._history[-self.window_size:]

    def record_result(self, tool_name: str, arguments: dict, result: Any) -> None:
        """更新最近一次匹配调用的结果"""
        for call in reversed(self._history):
            if call.tool_name == tool_name and call.arguments == arguments:
                call.result_summary = _summarize_result(result)
                break

    # ═══════════════════════════════════════════════════════
    # 检测
    # ═══════════════════════════════════════════════════════

    def check(self) -> StormSignal:
        """检查当前历史中是否存在 Call Storm。


        1. 文本层: 相同 tool_name + 参数相似 > threshold
        2. 行为层: 同一文件/资源被反复操作，结果没变化
        3. 语义层: context 语义相似（"我再试试 X"）
        """
        recent = self._history[-self.window_size:]
        if len(recent) < self.repeat_threshold:
            return StormSignal(detected=False)

        # ── 文本层 ──
        text_signal = self._check_text_layer(recent)
        if text_signal.detected:
            return text_signal

        # ── 行为层 ──
        behavior_signal = self._check_behavior_layer(recent)
        if behavior_signal.detected:
            return behavior_signal

        # ── 语义层 ──
        semantic_signal = self._check_semantic_layer(recent)
        if semantic_signal.detected:
            return semantic_signal

        return StormSignal(detected=False)

    def _check_text_layer(self, recent: list[CallRecord]) -> StormSignal:
        """文本层: 相同 tool 名 + 参数高度相似。

        查找最近 N 个调用中，至少 repeat_threshold 个相同的 (tool_name, 相似参数)。
        """
        by_tool: dict[str, list[CallRecord]] = {}
        for call in recent:
            by_tool.setdefault(call.tool_name, []).append(call)

        for tool_name, calls in by_tool.items():
            if len(calls) < self.repeat_threshold:
                continue

            # 检查参数相似度
            max_similarity = 0.0
            similar_group: list[CallRecord] = []

            for i, c1 in enumerate(calls):
                group = [c1]
                for j, c2 in enumerate(calls):
                    if i >= j:
                        continue
                    sim = _args_similarity(c1.arguments, c2.arguments)
                    if sim >= self.similarity_threshold:
                        group.append(c2)
                        max_similarity = max(max_similarity, sim)

                if len(group) >= self.repeat_threshold:
                    similar_group = group
                    break

            if similar_group and max_similarity >= self.similarity_threshold:
                return StormSignal(
                    detected=True,
                    level="text",
                    pattern_description=(
                        f"Tool `{tool_name}` called {len(similar_group)} times "
                        f"with near-identical arguments (similarity={max_similarity:.0%})"
                    ),
                    repeated_calls=similar_group,
                    similarity_score=max_similarity,
                    suggested_action=f"suppress:{tool_name}",
                )

        return StormSignal(detected=False)

    def _check_behavior_layer(self, recent: list[CallRecord]) -> StormSignal:
        """行为层: 同一文件/函数被反复操作，结果无变化。

        启发式:
        - extract file paths from arguments
        - same file + same tool + same result → behavioral loop
        """
        by_target: dict[tuple[str, str], list[CallRecord]] = {}
        for call in recent:
            target = _extract_target_file(call.arguments)
            if not target:
                continue
            key = (call.tool_name, target)
            by_target.setdefault(key, []).append(call)

        for (tool_name, target), calls in by_target.items():
            if len(calls) < self.repeat_threshold:
                continue

            # 检查结果是否一致（操作无效）
            results = [c.result_summary for c in calls if c.result_summary]
            if len(results) >= self.repeat_threshold:
                unique_results = set(results)
                if len(unique_results) <= 1:
                    return StormSignal(
                        detected=True,
                        level="behavior",
                        pattern_description=(
                            f"Tool `{tool_name}` repeatedly operates on `{target}` "
                            f"({len(calls)} times) with no progress — results unchanged"
                        ),
                        repeated_calls=calls,
                        similarity_score=1.0,
                        suggested_action="force_approach_change",
                    )

        return StormSignal(detected=False)

    def _check_semantic_layer(self, recent: list[CallRecord]) -> StormSignal:
        """语义层: agent 连续提到'我试试 X'但 X 是同一方案变体。

        检测 context_snippet 中:
        - "I'll try", "let me try", "I will attempt", "我试试" 等模式
        - 提取 try 后面的动词短语 → 比较相似度
        """
        try_phrases: list[tuple[CallRecord, str]] = []
        try_pattern = re.compile(
            r"(?:I'?ll?\s+try|let\s+me\s+try|I\s+will\s+(?:try|attempt)|"
            r"trying\s+to|attempting\s+to)\s+(.{10,80})",
            re.IGNORECASE,
        )

        for call in recent[-self.context_window:]:
            if not call.context_snippet:
                continue
            matches = try_pattern.findall(call.context_snippet)
            for match in matches:
                try_phrases.append((call, match.strip().lower()))

        if len(try_phrases) < self.repeat_threshold:
            return StormSignal(detected=False)

        # 比较提取的"try"短语是否语义相似
        from difflib import SequenceMatcher

        for i, (call1, phrase1) in enumerate(try_phrases):
            similar_count = 1
            group = [call1]
            for j, (call2, phrase2) in enumerate(try_phrases):
                if i >= j:
                    continue
                ratio = SequenceMatcher(None, phrase1, phrase2).ratio()
                if ratio >= 0.7:  # 语义层用稍低的阈值
                    similar_count += 1
                    group.append(call2)

            if similar_count >= self.repeat_threshold:
                return StormSignal(
                    detected=True,
                    level="semantic",
                    pattern_description=(
                        f"Agent repeatedly tries variations of same approach "
                        f"({similar_count} attempts): '{phrase1[:60]}...'"
                    ),
                    repeated_calls=group,
                    similarity_score=0.7,
                    suggested_action="inject_reflection",
                )

        return StormSignal(detected=False)

    # ═══════════════════════════════════════════════════════
    # 反思注入
    # ═══════════════════════════════════════════════════════

    def build_reflection_prompt(self, signal: StormSignal) -> str:
        """根据 Storm 信号生成反思提示。


        - text: 禁止重复调用，要求用不同工具/参数
        - behavior: 指出无效操作，要求分析根本原因
        - semantic: 强制换约束，"禁止再次尝试已失败的方案"
        """
        if signal.level == "text":
            return self._build_text_reflection(signal)
        elif signal.level == "behavior":
            return self._build_behavior_reflection(signal)
        elif signal.level == "semantic":
            return self._build_semantic_reflection(signal)
        else:
            return self._build_generic_reflection(signal)

    def _build_text_reflection(self, signal: StormSignal) -> str:
        tool_names = list(set(c.tool_name for c in signal.repeated_calls))
        return (
            f"⚠️ **Call Storm Detected (text layer)**\n\n"
            f"You have called `{', '.join(tool_names)}` with nearly identical arguments "
            f"{len(signal.repeated_calls)} times (similarity: {signal.similarity_score:.0%}).\n\n"
            f"**Action Required**:\n"
            f"1. DO NOT call `{', '.join(tool_names)}` with the same or similar arguments again.\n"
            f"2. Analyze why the previous attempts failed.\n"
            f"3. Propose a DIFFERENT approach — use a different tool, or change the strategy.\n"
            f"4. If stuck, summarize what you've learned and escalate."
        )

    def _build_behavior_reflection(self, signal: StormSignal) -> str:
        targets = list(set(
            _extract_target_file(c.arguments) for c in signal.repeated_calls
            if _extract_target_file(c.arguments)
        ))
        return (
            f"⚠️ **Behavioral Loop Detected**\n\n"
            f"Repeated operations on `{', '.join(targets)}` have produced no progress. "
            f"The same tool was called {len(signal.repeated_calls)} times with no change in results.\n\n"
            f"**Action Required**:\n"
            f"1. STOP operating on `{', '.join(targets)}`.\n"
            f"2. Explain the ROOT CAUSE of why your changes aren't working.\n"
            f"3. Propose a fundamentally different solution — not a parameter tweak.\n"
            f"4. Consider: is the problem statement correct? Are you solving the right problem?"
        )

    def _build_semantic_reflection(self, signal: StormSignal) -> str:
        return (
            f"⚠️ **Approach Exhaustion Detected**\n\n"
            f"You have attempted variations of the same approach "
            f"{len(signal.repeated_calls)} times without success.\n\n"
            f"**Critical — Forced Constraint Change**:\n"
            f"1. The approach `{signal.pattern_description}` is BANNED for the remainder of this task.\n"
            f"2. You MUST choose from a COMPLETELY DIFFERENT category of solutions.\n"
            f"3. If no alternative exists, explain why and escalate.\n"
            f"4. DO NOT propose any variant of the banned approach."
        )

    def _build_generic_reflection(self, signal: StormSignal) -> str:
        return (
            f"⚠️ **Repetitive Pattern Detected**\n\n"
            f"Pattern: {signal.pattern_description}\n\n"
            f"Please stop and reconsider your approach before continuing."
        )

    # ═══════════════════════════════════════════════════════
    # 抑制
    # ═══════════════════════════════════════════════════════

    def is_suppressed(self, tool_name: str, arguments: dict) -> bool:
        """检查某个调用是否已被抑制"""
        sig = _normalize_args_signature(arguments)
        key = f"{tool_name}:{sig}"
        return key in self._suppressed_calls

    def suppress(self, tool_name: str, arguments: dict) -> None:
        """标记一个调用模式为已抑制"""
        sig = _normalize_args_signature(arguments)
        key = f"{tool_name}:{sig}"
        self._suppressed_calls.add(key)

    def clear_suppressed(self) -> None:
        """清除抑制列表（任务切换时调用）"""
        self._suppressed_calls.clear()

    # ═══════════════════════════════════════════════════════
    # 状态管理
    # ═══════════════════════════════════════════════════════

    def reset(self) -> None:
        """重置检测器历史（新任务开始时调用）"""
        self._history.clear()
        self._suppressed_calls.clear()

    def snapshot(self) -> dict:
        """导出当前状态（用于 checkpoint / 中断恢复）"""
        return {
            "history": [
                {
                    "tool_name": c.tool_name,
                    "arguments": c.arguments,
                    "timestamp": c.timestamp,
                    "result_summary": c.result_summary,
                    "task_id": c.task_id,
                }
                for c in self._history
            ],
            "suppressed": list(self._suppressed_calls),
        }

    def restore(self, state: dict) -> None:
        """从快照恢复状态"""
        self._history = [
            CallRecord(
                tool_name=c["tool_name"],
                arguments=c["arguments"],
                timestamp=c.get("timestamp", time.time()),
                result_summary=c.get("result_summary", ""),
                task_id=c.get("task_id", ""),
            )
            for c in state.get("history", [])
        ]
        self._suppressed_calls = set(state.get("suppressed", []))


# ═══════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════

def _normalize_args_signature(arguments: dict) -> str:
    """参数签名的标准化表示。

    排序 key:value 对 → JSON → 用于比对和哈希。
    数值 tolerance: 不在此层处理（文本比对用相似度而非相等）。
    """
    if not arguments:
        return "{}"
    try:
        return json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(sorted(arguments.items()))


def _args_similarity(args1: dict, args2: dict) -> float:
    """计算两个参数字典的文本相似度。

    算法:
    1. 提取所有 key:value 对
    2. Jaccard-like: 匹配的 key:value 对数 / max(len1, len2)
    3. 对数值型 value 做比例比较（而非严格相等）
    """
    if not args1 and not args2:
        return 1.0
    if not args1 or not args2:
        return 0.0

    all_keys = set(args1.keys()) | set(args2.keys())
    if not all_keys:
        return 1.0

    matches = 0
    for key in all_keys:
        v1 = args1.get(key)
        v2 = args2.get(key)

        if v1 == v2:
            matches += 1
        elif isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            # 数值: ±5% 内算匹配
            try:
                ratio = min(v1, v2) / max(v1, v2) if max(v1, v2) != 0 else 1.0
                if ratio >= 0.95:
                    matches += 0.8  # 部分匹配
            except (ZeroDivisionError, TypeError):
                pass
        elif isinstance(v1, str) and isinstance(v2, str):
            # 字符串: 编辑距离
            from difflib import SequenceMatcher
            str_sim = SequenceMatcher(None, v1, v2).ratio()
            if str_sim >= 0.8:
                matches += str_sim

    return matches / len(all_keys)


def _extract_target_file(arguments: dict) -> str:
    """从参数中提取目标文件/资源路径。

    检查常见文件路径键名: file, path, filepath, target, src, dest, output
    """
    if not arguments:
        return ""

    path_keys = ["file", "path", "file_path", "filepath",
                 "target", "src", "source", "dest", "destination",
                 "output", "input", "config", "cwd"]

    for key in path_keys:
        val = arguments.get(key)
        if isinstance(val, str) and val:
            # 简单启发式: 包含 / 或 .py/.json/.yaml 等扩展名
            if "/" in val or "\\" in val or any(
                val.endswith(ext) for ext in (".py", ".json", ".yaml", ".yml", ".toml", ".md", ".txt")
            ):
                return val
    return ""


def _summarize_result(result: Any) -> str:
    """将工具结果压缩为短描述"""
    if result is None:
        return "none"
    if isinstance(result, dict):
        success = result.get("success", result.get("ok", None))
        error = result.get("error", "")
        if success is True:
            return "success"
        if success is False:
            return f"failed: {str(error)[:80]}"
        return "dict_result"
    if isinstance(result, str):
        return f"text({len(result)} chars)"
    if isinstance(result, (int, float, bool)):
        return str(result)
    return type(result).__name__
