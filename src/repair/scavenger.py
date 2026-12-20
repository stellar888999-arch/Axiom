"""
R1 — Scavenger: 扫描 reasoning_content 中"想了但没输出"的 tool_call


  DeepSeek-R1/Pro 在 reasoning_content 中描述了工具调用意图，
  但 tool_calls 字段为空 — 模型"想了但忘了写"。

机制:
  1. DSML 标签扫描: <tool_call>...</tool_call> / <function>...</function>
  2. 裸 JSON 块扫描: {"name": "...", "arguments": {...}}
  3. 提取后注入到消息流中作为正式 tool_call

挂载点: Model Adapter 输出端 (热路径，零 LLM 成本)
触发条件: response.tool_calls 为空 且 response.content 有 reasoning_content
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass
class ScavengedCall:
    """从 reasoning_content 中抢救出的 tool_call"""
    name: str
    arguments: dict
    source: str           # "dsml" | "json_block"
    raw_match: str        # 原始匹配文本
    confidence: float     # 0.0 ~ 1.0 (DSML > JSON block)


# ═══════════════════════════════════════════════════════════════
# Scavenger
# ═══════════════════════════════════════════════════════════════

class Scavenger:
    """Reasoning Content 扫描器 — 从推理文本中捞回遗忘的 tool_call。

    使用方式:
        calls = Scavenger.scan(reasoning_content)
        if calls:
            response.tool_calls = [c.to_tool_call_dict() for c in calls]
    """

    # ── DSML 标签模式 ─────────────────────────────────────
    # 匹配 <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    # 或 <function>...</function> / <tool>...</tool>
    DSML_PATTERNS: list[tuple[str, str]] = [
        # (标签名, 正则)
        ("tool_call", r'<tool_call>\s*(\{.*?\})\s*</tool_call>'),
        ("function",  r'<function_call>\s*(\{.*?\})\s*</function_call>'),
        ("tool",      r'<tool>\s*(\{.*?\})\s*</tool>'),
        # DSML 变体: name + args 分开
        ("tool_call_kv",
         r'<tool_call>\s*<name>(.*?)</name>\s*<arguments>(.*?)</arguments>\s*</tool_call>'),
    ]

    # ── 裸 JSON 模式 ─────────────────────────────────────
    # 在 reasoning 文本中找 {"name": "...", "arguments": {...}} 形状的 JSON
    # 注意: 用非贪婪匹配，避免跨多个 JSON 块合并
    BARE_JSON_PATTERN = re.compile(
        r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{[^}]+\})\s*\}',
        re.DOTALL,
    )

    # reasoning_content 中常见的工具调用信号词
    TOOL_SIGNAL_WORDS: list[str] = [
        "call the tool", "using the tool", "I will call",
        "I'll call", "execute the tool", "run the tool",
        "let me call", "I should call", "I need to call",
        "tool_call", "function_call",
    ]

    @classmethod
    def scan(cls, reasoning_content: str) -> list[ScavengedCall]:
        """扫描 reasoning_content，提取所有可能的 tool_call。

        Args:
            reasoning_content: 模型的思考过程文本

        Returns:
            按 confidence 降序排列的 ScavengedCall 列表
        """
        if not reasoning_content or not reasoning_content.strip():
            return []

        results: list[ScavengedCall] = []

        # Step 1: DSML 标签扫描 (高置信度)
        results.extend(cls._scan_dsml(reasoning_content))

        # Step 2: 裸 JSON 块扫描 (中置信度)
        results.extend(cls._scan_bare_json(reasoning_content))

        results.sort(key=lambda c: c.confidence, reverse=True)

        # Step 3: 按 (name, arguments) 去重 — DSML 包裹的 JSON 会被裸 JSON regex 二次命中
        #   (同一调用以 dsml:xxx + json_block 两种 source 各提取一次, 审计发现)
        #   排序后首个即最高置信度 (DSML 0.95 > 裸JSON 0.70)，保留它、丢弃重复
        deduped: list[ScavengedCall] = []
        seen: set[tuple[str, str]] = set()
        for call in results:
            key = (call.name, json.dumps(call.arguments, sort_keys=True, default=str))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(call)
        return deduped

    @classmethod
    def _scan_dsml(cls, text: str) -> list[ScavengedCall]:
        """扫描 DSML 标签包裹的工具调用"""
        results: list[ScavengedCall] = []

        for tag_name, pattern in cls.DSML_PATTERNS:
            matches = re.finditer(pattern, text, re.DOTALL)
            for match in matches:
                try:
                    if tag_name == "tool_call_kv":
                        # KV 变体: name 和 arguments 分离
                        name = match.group(1).strip()
                        args_str = match.group(2).strip()
                        arguments = json.loads(args_str) if args_str else {}
                    else:
                        # JSON 变体: 整个 JSON 块
                        json_str = match.group(1)
                        obj = json.loads(json_str)
                        name = obj.get("name", obj.get("function", ""))
                        arguments = obj.get("arguments", obj.get("parameters", {}))

                    if name and isinstance(arguments, dict):
                        results.append(ScavengedCall(
                            name=name,
                            arguments=arguments,
                            source=f"dsml:{tag_name}",
                            raw_match=match.group(0),
                            confidence=0.95,  # DSML 标签 → 高置信度
                        ))
                except (json.JSONDecodeError, AttributeError, IndexError):
                    continue

        return results

    @classmethod
    def _scan_bare_json(cls, text: str) -> list[ScavengedCall]:
        """扫描推理文本中的裸 JSON 工具调用块"""
        results: list[ScavengedCall] = []

        matches = cls.BARE_JSON_PATTERN.finditer(text)
        for match in matches:
            try:
                name = match.group(1)
                args_str = match.group(2)

                # 尝试解析 arguments
                arguments = json.loads(args_str)
                if not isinstance(arguments, dict):
                    continue

                # 验证: name 应该看起来像一个工具名
                if not cls._looks_like_tool_name(name):
                    continue

                results.append(ScavengedCall(
                    name=name,
                    arguments=arguments,
                    source="json_block",
                    raw_match=match.group(0),
                    confidence=0.70,  # 裸 JSON → 中置信度
                ))
            except (json.JSONDecodeError, AttributeError):
                continue

        return results

    @classmethod
    def _looks_like_tool_name(cls, name: str) -> bool:
        """启发式判断: 这个名字像工具名吗？"""
        if not name:
            return False
        # 工具名通常: 小写字母 + 下划线/点号，不含空格
        if " " in name:
            return False
        # 排除明显的非工具名
        if len(name) < 2 or len(name) > 64:
            return False
        # 应该是 snake_case 或 kebab-case 或 dot.separated
        if not re.match(r'^[a-z][a-z0-9._\-]*$', name):
            return False
        return True

    @classmethod
    def has_forgotten_calls(
        cls,
        tool_calls: list[dict] | None,
        reasoning_content: str | None = None,
        content: str | None = None,
    ) -> bool:
        """检查本轮响应是否需要 Scavenger 介入。

        条件:
        - tool_calls 为空或 None
        - reasoning_content 或 content 包含工具调用信号

        Args:
            tool_calls: ModelResponse.tool_calls
            reasoning_content: 模型的 reasoning_content (如果有)
            content: ModelResponse.content (可能包含 JSON tool_call)
        """
        if tool_calls and len(tool_calls) > 0:
            return False  # 已经输出了 tool_call，不需要 scavenge

        search_text = " ".join(filter(None, [reasoning_content or "", content or ""]))
        if not search_text.strip():
            return False

        # 检查信号词
        lower_text = search_text.lower()
        if any(signal.lower() in lower_text for signal in cls.TOOL_SIGNAL_WORDS):
            return True

        # 检查 DSML 标签
        if "<tool_call>" in search_text or "<function_call>" in search_text:
            return True

        # 检查裸 JSON
        if cls.BARE_JSON_PATTERN.search(search_text):
            return True

        return False

    @classmethod
    def extract_and_convert(
        cls,
        reasoning_content: str,
        content: str = "",
    ) -> list[dict]:
        """一站式: 扫描 → 转换为 tool_calls dict 格式。

        返回格式与 ModelResponse.tool_calls 兼容:
            [{"id": "scavenged_<n>", "name": "...", "arguments": {...}}]
        """
        results = cls.scan(reasoning_content)
        if not results:
            # Fallback: 也搜 content (某些模型在 content 中输出 JSON)
            results = cls.scan(content)

        tool_calls = []
        for i, call in enumerate(results):
            tool_calls.append({
                "id": f"scavenged_{i}",
                "name": call.name,
                "arguments": call.arguments,
            })
        return tool_calls
