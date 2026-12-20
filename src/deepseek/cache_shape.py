"""
C1 — CacheShapeManager: Prefix Cache 不变式管理

借鉴 Reasonix internal/agent/cache_shape.go:

核心职责:
1. Session 启动时拍 Prefix 快照（SHA-256）
2. 每轮结束后对比快照 → 诊断 cache miss 原因
3. 接口: capture() / compare() / diagnostics

三条铁律:
1. System Prompt + Tool Schema = 写入后不可变
2. 任何变化 = 可追踪的 cache miss（diagnostics 告诉你原因）
3. Tool Schema 必须确定性排序后哈希（否则相同 schema 不同顺序 = 假 miss）
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class PrefixShape:
    """一次快照: 描述了 Prefix 的完整哈希状态。

    Reasonix 源码对应: internal/agent/cache_shape.go PrefixShape
    """
    system_hash: str       # system prompt SHA-256 前 16 位 hex
    tools_hash: str        # tool schemas (排序后) SHA-256 前 16 位 hex
    prefix_hash: str       # system + tools 组合哈希
    tool_schema_tokens: int # tool schemas 估算 token 数
    tool_count: int         # 工具数量


@dataclass(frozen=True)
class CacheDiagnostics:
    """一次对比结果: 描述两次快照之间的变化。

    Reasonix 源码对应: internal/agent/cache_shape.go CacheDiagnostics
    """
    prefix_hash: str
    prefix_changed: bool
    change_reasons: tuple[str, ...]  # "system" | "tools" | "tool_count"
    system_hash: str
    tools_hash: str
    tool_schema_tokens: int


@dataclass
class CacheStats:
    """跨 turn 累积的 cache 统计"""
    total_turns: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    miss_reasons: dict[str, int] = field(default_factory=dict)  # reason → count
    total_tokens_saved: int = 0  # 估算节省的 token 数

    @property
    def hit_rate(self) -> float:
        if self.total_turns == 0:
            return 1.0
        return self.cache_hits / self.total_turns


# ═══════════════════════════════════════════════════════════════
# CacheShapeManager
# ═══════════════════════════════════════════════════════════════

class CacheShapeManager:
    """管理 Prefix Cache 的"形状"——确保每次 API 调用的前缀尽可能稳定。

    使用方式:
        mgr = CacheShapeManager()

        # Session 启动时拍快照
        shape = mgr.capture(system_prompt="...", tools=[...])

        # 每轮后对比（如果有新的 usage 数据）
        diag = mgr.compare(previous_shape, current_shape)
        if diag.prefix_changed:
            logger.warning(f"Cache miss: {diag.change_reasons}")
    """

    # ── 快照 ──
    @staticmethod
    def capture(
        system_prompt: str,
        tools: list[dict[str, Any]],
        tool_schemas: list[Any] | None = None,
    ) -> PrefixShape:
        """Session 启动时拍 Prefix 快照。

        对 system prompt + tool schemas 进行 SHA-256 哈希，
        之后的每个 turn 都应该对比此快照。

        Args:
            system_prompt: Agent 的固定 system prompt
            tools: 工具 schema 列表 (dict 格式，将被确定性排序后哈希)
            tool_schemas: 可选的强类型 ToolSchema 列表
        """
        # 确定性排序 tool schemas（Reasonix cache_shape.go:51-63）
        if tool_schemas:
            sorted_schemas = CacheShapeManager._sort_tool_schemas(tool_schemas)
        else:
            sorted_schemas = CacheShapeManager._sort_tool_dicts(tools)

        tools_json = json.dumps(sorted_schemas, ensure_ascii=False, sort_keys=True)
        system_hash = _short_hash(system_prompt)
        tools_hash = _short_hash(tools_json)
        combined_hash = _short_hash(
            json.dumps(
                {"system": system_prompt, "tools": tools_json},
                ensure_ascii=False,
            )
        )
        tool_tokens = _estimate_tokens(tools_json)

        return PrefixShape(
            system_hash=system_hash,
            tools_hash=tools_hash,
            prefix_hash=combined_hash,
            tool_schema_tokens=tool_tokens,
            tool_count=len(sorted_schemas),
        )

    @staticmethod
    def _sort_tool_schemas(tool_schemas) -> list[dict]:
        """确定性排序 ToolSchema 对象 → dict 列表。

        排序键: name → description → parameters (JSON string)
        参考 Reasonix cache_shape.go:51-63
        """
        result = []
        for t in tool_schemas:
            if hasattr(t, "__dict__"):
                d = {
                    "name": getattr(t, "name", ""),
                    "description": getattr(t, "description", ""),
                    "parameters": getattr(t, "parameters", {}),
                }
            elif isinstance(t, dict):
                d = t
            else:
                d = {"name": str(t)}
            result.append(d)

        result.sort(key=lambda d: (
            d.get("name", ""),
            d.get("description", ""),
            json.dumps(d.get("parameters", {}), ensure_ascii=False, sort_keys=True),
        ))
        return result

    @staticmethod
    def _sort_tool_dicts(tools: list[dict]) -> list[dict]:
        """确定性排序 dict 格式的 tool schemas"""
        sorted_tools = list(tools)
        sorted_tools.sort(key=lambda d: (
            d.get("name", ""),
            d.get("description", ""),
            json.dumps(d.get("parameters", {}), ensure_ascii=False, sort_keys=True),
        ))
        return sorted_tools

    # ── 对比 ──

    @staticmethod
    def compare(prev: PrefixShape, curr: PrefixShape) -> CacheDiagnostics:
        """对比两次快照，诊断 cache miss 原因。

        Reasonix 源码对应: internal/agent/cache_shape.go CompareShape()
        """
        reasons: list[str] = []

        if prev.system_hash != "" and prev.system_hash != curr.system_hash:
            reasons.append("system")
        if prev.tools_hash != "" and prev.tools_hash != curr.tools_hash:
            reasons.append("tools")
        if prev.tool_count != curr.tool_count:
            reasons.append("tool_count")

        # 即使 hash 没变但 tool count 变了 → 也有问题（罕见的 hash 碰撞）
        return CacheDiagnostics(
            prefix_hash=curr.prefix_hash,
            prefix_changed=len(reasons) > 0,
            change_reasons=tuple(reasons),
            system_hash=curr.system_hash,
            tools_hash=curr.tools_hash,
            tool_schema_tokens=curr.tool_schema_tokens,
        )

    # ── 统计 ──

    @staticmethod
    def record_turn(
        stats: CacheStats,
        diagnostics: CacheDiagnostics,
        prompt_tokens: int = 0,
        cache_hit_tokens: int = 0,
    ) -> CacheStats:
        """记录一 turn 的 cache 表现"""
        stats.total_turns += 1
        if diagnostics.prefix_changed:
            stats.cache_misses += 1
            for reason in diagnostics.change_reasons:
                stats.miss_reasons[reason] = stats.miss_reasons.get(reason, 0) + 1
        else:
            stats.cache_hits += 1
            stats.total_tokens_saved += prompt_tokens  # 整个 prompt 都是 cache hit

        if cache_hit_tokens > 0:
            stats.total_tokens_saved += cache_hit_tokens

        return stats

    @staticmethod
    def validate_injection_point(
        previous_system_hash: str,
        current_system_hash: str,
    ) -> bool:
        """验证: system prompt 是否在 session 中间被修改了。

        返回 True = 安全（未修改），False = 危险（被改了，会碎 cache）
        """
        if previous_system_hash != current_system_hash:
            logger.critical(
                f"CacheShapeManager: SYSTEM PROMPT CHANGED! "
                f"prev={previous_system_hash[:8]}... curr={current_system_hash[:8]}... "
                f"This will BREAK DeepSeek prefix cache for the rest of the session."
            )
            return False
        return True


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def _short_hash(content: str) -> str:
    """SHA-256 前 16 位 hex → 既短又足够唯一。

    Reasonix cache_shape.go:29-33
    """
    if isinstance(content, str):
        content = content.encode("utf-8")
    return hashlib.sha256(content).hexdigest()[:16]


def _estimate_tokens(text: str) -> int:
    """粗略 token 估算（~4 chars/token）。

    Reasonix cache_shape.go:99-105
    """
    if not text:
        return 0
    return len(text) // 4
