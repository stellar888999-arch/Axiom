"""
DeepSeek 适配层测试

测试 D1-D3 的核心逻辑:
- D3: Model Capabilities 矩阵正确性
- D1: API Adapter 请求构建 + reasoning_content 回传 + tool pairing 清洗
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.deepseek.model_capabilities import (
    DeepSeekModel,
    get_model_capabilities,
    requires_reasoning_echo,
)
from src.deepseek.api_adapter import (
    DeepSeekAdapter,
    DeepSeekConfig,
    _sanitize_tool_pairing,
)
from src.model_adapter.base import ModelMessage


def test_model_capabilities_flash():
    """D3: Flash 模型不需要 reasoning 回传"""
    caps = get_model_capabilities("deepseek-v4-flash")
    assert caps.thinking_supported is False
    assert caps.requires_tool_call_reasoning is False
    assert caps.supported_efforts == ()


def test_model_capabilities_pro():
    """D3: Pro 模型必须回传 reasoning_content"""
    caps = get_model_capabilities("deepseek-v4-pro")
    assert caps.thinking_supported is True
    assert caps.requires_tool_call_reasoning is True
    assert "high" in caps.supported_efforts
    assert "low" not in caps.supported_efforts


def test_model_capabilities_reasoner():
    """D3: Reasoner/R1 模型必须回传"""
    for name in ["deepseek-reasoner", "deepseek-r1"]:
        caps = get_model_capabilities(name)
        assert caps.requires_tool_call_reasoning is True
        assert caps.warn_missing_reasoning is True


def test_model_capabilities_fuzzy_match():
    """D3: 模糊匹配模型名"""
    assert get_model_capabilities("deepseek-v4-flash-2025").requires_tool_call_reasoning is False
    assert get_model_capabilities("deepseek-v4-pro-2025").requires_tool_call_reasoning is True
    assert get_model_capabilities("unknown-model").requires_tool_call_reasoning is False  # 默认 flash


def test_requires_reasoning_echo():
    """D3: 快速判断函数"""
    assert requires_reasoning_echo("deepseek-v4-flash") is False
    assert requires_reasoning_echo("deepseek-v4-pro") is True
    assert requires_reasoning_echo("deepseek-reasoner") is True


# ═══════════════════════════════════════════════════════
# D1: API Adapter 请求构建
# ═══════════════════════════════════════════════════════

def test_build_request_pro_includes_reasoning():
    """D1: Pro 模型的 assistant tool_calls 必须包含 reasoning_content"""
    config = DeepSeekConfig(model="deepseek-v4-pro", api_key="sk-test")
    adapter = DeepSeekAdapter(config)

    messages = [
        ModelMessage(role="user", content="test"),
        ModelMessage(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "name": "bash", "arguments": {"command": "ls"}}],
        ),
        ModelMessage(role="tool", tool_call_id="call_1", content="file list"),
    ]

    body = adapter._build_request_body(messages, tools=None)
    # Pro/Reasoner 的 assistant tool_calls 必须有 reasoning_content key
    assistant_msg = body["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert "reasoning_content" in assistant_msg, (
        "Pro must echo reasoning_content on tool_calls turns (even empty string)"
    )
    assert "thinking" in body


def test_build_request_flash_no_reasoning():
    """D1: Flash 模型的 assistant tool_calls 不需要 reasoning_content"""
    config = DeepSeekConfig(model="deepseek-v4-flash", api_key="sk-test")
    adapter = DeepSeekAdapter(config)

    messages = [
        ModelMessage(role="user", content="test"),
        ModelMessage(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "name": "bash", "arguments": {"command": "ls"}}],
        ),
        ModelMessage(role="tool", tool_call_id="call_1", content="file list"),
    ]

    body = adapter._build_request_body(messages, tools=None)
    assert body["model"] == "deepseek-flash"
    assistant_msg = body["messages"][1]
    # Flash 不要求 reasoning_content
    assert "reasoning_content" not in assistant_msg or assistant_msg.get("reasoning_content") == ""
    # Flash 设置 thinking.type=disabled
    assert body["thinking"] == {"type": "disabled"}


def test_build_request_thinking_type():
    """D1: thinking.type 字段正确设置"""
    # Pro
    pro = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-pro", api_key="sk-test"))
    pro_body = pro._build_request_body([ModelMessage(role="user", content="hi")])
    assert pro_body["thinking"] == {"type": "enabled"}

    # Flash
    flash = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-flash", api_key="sk-test"))
    flash_body = flash._build_request_body([ModelMessage(role="user", content="hi")])
    assert flash_body["thinking"] == {"type": "disabled"}


def test_build_request_reasoning_effort():
    """Without an override, Pro sends high and Flash disables thinking."""
    pro = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-pro", api_key="sk-test"))
    body = pro._build_request_body([ModelMessage(role="user", content="hi")])
    assert body.get("reasoning_effort") == "high"

    flash = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-flash", api_key="sk-test"))
    body = flash._build_request_body([ModelMessage(role="user", content="hi")])
    assert "reasoning_effort" not in body


def test_flash_max_replays_reasoning_for_tool_calls():
    adapter = DeepSeekAdapter(DeepSeekConfig(model="deepseek-flash", reasoning_effort="max"))
    messages = [
        ModelMessage("user", "Inspect the state"),
        ModelMessage("assistant", "", reasoning_content="Look up the current state.",
                     tool_calls=[{"id": "call_1", "name": "inspect", "arguments": {}}]),
        ModelMessage("tool", "ready", tool_call_id="call_1"),
    ]
    body = adapter._build_request_body(messages, tools=[{"name": "inspect"}])
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "max"
    assert body["messages"][1]["reasoning_content"] == messages[1].reasoning_content


def test_sanitize_tool_pairing_clean():
    """D1: 清洗孤立的 tool_calls"""
    # 正常消息: assistant(tool_calls) + tool results
    clean = [
        ModelMessage(role="user", content="run ls"),
        ModelMessage(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "name": "bash", "arguments": {"command": "ls"}}],
        ),
        ModelMessage(role="tool", tool_call_id="call_1", content="file list"),
    ]
    result = _sanitize_tool_pairing(clean)
    assert len(result) == 3, f"Clean messages should pass through, got {len(result)}"


def test_sanitize_tool_pairing_orphan():
    """D1: 尾部孤立的 assistant(tool_calls) 应被移除"""
    orphan = [
        ModelMessage(role="user", content="run ls"),
        ModelMessage(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "name": "bash", "arguments": {"command": "ls"}}],
        ),
        # 缺少 tool result!
    ]
    result = _sanitize_tool_pairing(orphan)
    # 孤立的 assistant 应该被移除
    assistant_msgs = [m for m in result if m.role == "assistant"]
    assert len(assistant_msgs) == 0, f"Orphan assistant should be removed, got {len(assistant_msgs)}"


def test_count_tokens():
    """D1: token 估算"""
    adapter = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-flash", api_key="sk-test"))
    msgs = [ModelMessage(role="user", content="Hello, this is a test message with some content")]
    tokens = adapter.count_tokens(msgs)
    assert 10 < tokens < 30, f"Expected ~13 tokens for ~50 chars, got {tokens}"


# ═══════════════════════════════════════════════════════
# C1: CacheShapeManager — Prefix 不变式
# ═══════════════════════════════════════════════════════

def test_cache_shape_capture():
    """C1: 拍快照 → system + tools 哈希"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "You are a helpful assistant."
    tools = [
        {"name": "bash", "description": "Run shell commands", "parameters": {"type": "object"}},
        {"name": "git", "description": "Git version control", "parameters": {"type": "object"}},
    ]

    shape = CacheShapeManager.capture(system, tools)
    assert len(shape.system_hash) == 16
    assert len(shape.tools_hash) == 16
    assert len(shape.prefix_hash) == 16
    assert shape.tool_count == 2


def test_cache_shape_deterministic():
    """C1: 相同输入 → 相同哈希（确定性）"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "test"
    tools = [
        {"name": "bash", "description": "shell", "parameters": {}},
        {"name": "git", "description": "vcs", "parameters": {}},
    ]

    s1 = CacheShapeManager.capture(system, tools)
    s2 = CacheShapeManager.capture(system, tools)
    assert s1.prefix_hash == s2.prefix_hash, "Same input must produce same hash"


def test_cache_shape_different_system():
    """C1: system prompt 变 → 哈希不同"""
    from src.deepseek.cache_shape import CacheShapeManager

    tools = [{"name": "bash", "description": "shell", "parameters": {}}]
    s1 = CacheShapeManager.capture("prompt A", tools)
    s2 = CacheShapeManager.capture("prompt B", tools)
    assert s1.system_hash != s2.system_hash
    assert s1.prefix_hash != s2.prefix_hash


def test_cache_shape_different_tools():
    """C1: tool 变 → 哈希不同"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "test"
    s1 = CacheShapeManager.capture(system, [{"name": "bash", "description": "s", "parameters": {}}])
    s2 = CacheShapeManager.capture(system, [{"name": "git", "description": "v", "parameters": {}}])
    assert s1.tools_hash != s2.tools_hash


def test_cache_shape_tool_order_invariant():
    """C1: 工具注册顺序不影响哈希（确定性排序）"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "test"
    order_a = [
        {"name": "bash", "description": "shell", "parameters": {}},
        {"name": "git", "description": "vcs", "parameters": {}},
    ]
    order_b = [
        {"name": "git", "description": "vcs", "parameters": {}},
        {"name": "bash", "description": "shell", "parameters": {}},
    ]
    assert CacheShapeManager.capture(system, order_a).tools_hash == \
           CacheShapeManager.capture(system, order_b).tools_hash, \
           "Tool order must not affect hash"


def test_cache_diagnostics_hit():
    """C1: 相同快照 → cache hit"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "test"
    tools = [{"name": "bash", "description": "s", "parameters": {}}]
    prev = CacheShapeManager.capture(system, tools)
    curr = CacheShapeManager.capture(system, tools)

    diag = CacheShapeManager.compare(prev, curr)
    assert diag.prefix_changed is False
    assert len(diag.change_reasons) == 0


def test_cache_diagnostics_miss_system():
    """C1: system prompt 变 → cache miss → reason: system"""
    from src.deepseek.cache_shape import CacheShapeManager

    tools = [{"name": "bash", "description": "s", "parameters": {}}]
    prev = CacheShapeManager.capture("prompt A", tools)
    curr = CacheShapeManager.capture("prompt B", tools)

    diag = CacheShapeManager.compare(prev, curr)
    assert diag.prefix_changed is True
    assert "system" in diag.change_reasons


def test_cache_diagnostics_miss_tools():
    """C1: tool 变 → cache miss → reason: tools"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "test"
    prev = CacheShapeManager.capture(system, [{"name": "bash", "description": "s", "parameters": {}}])
    curr = CacheShapeManager.capture(system, [{"name": "git", "description": "v", "parameters": {}}])

    diag = CacheShapeManager.compare(prev, curr)
    assert diag.prefix_changed is True
    assert "tools" in diag.change_reasons


def test_cache_stats():
    """C1: CacheStats 累积统计"""
    from src.deepseek.cache_shape import CacheShapeManager, CacheStats

    system = "test"
    tools = [{"name": "bash", "description": "s", "parameters": {}}]
    s1 = CacheShapeManager.capture(system, tools)
    s2 = CacheShapeManager.capture(system + "x", tools)  # system changed

    stats = CacheStats()
    CacheShapeManager.record_turn(stats, CacheShapeManager.compare(s1, s1))  # hit
    CacheShapeManager.record_turn(stats, CacheShapeManager.compare(s1, s1))  # hit
    CacheShapeManager.record_turn(stats, CacheShapeManager.compare(s1, s2))  # miss

    assert stats.total_turns == 3
    assert stats.cache_hits == 2
    assert stats.cache_misses == 1
    assert stats.hit_rate == 2 / 3
    assert "system" in stats.miss_reasons


def test_validate_injection_point():
    """C1: 检测 system prompt 是否在 session 中间被篡改"""
    from src.deepseek.cache_shape import CacheShapeManager

    system = "original prompt"
    tools = [{"name": "bash", "description": "s", "parameters": {}}]
    shape = CacheShapeManager.capture(system, tools)

    # 模拟: 新 shape 使用了相同的 system prompt → OK
    assert CacheShapeManager.validate_injection_point(shape.system_hash, shape.system_hash) is True

    # 模拟: 不同的 system prompt → 报警
    assert CacheShapeManager.validate_injection_point(shape.system_hash, "different_hash") is False


# ═══════════════════════════════════════════════════════
# C2: ToolRegistry 确定性排序
# ═══════════════════════════════════════════════════════

def test_tool_registry_sorted_schemas():
    """C2: get_schemas_sorted() 按确定性顺序输出"""
    from src.tools.base import ToolRegistry

    schemas = ToolRegistry.get_schemas_sorted()
    assert len(schemas) >= 7  # 7 built-in tools

    # 验证排序: name 递增
    names = [s["name"] for s in schemas]
    assert names == sorted(names), f"Tool schemas must be sorted by name, got {names}"


def test_tool_registry_count():
    """C2: get_tool_count() 用于 cache miss 诊断"""
    from src.tools.base import ToolRegistry

    count = ToolRegistry.get_tool_count()
    assert count >= 7


# ═══════════════════════════════════════════════════════
# 集成: Model Capabilities → API Adapter
# ═══════════════════════════════════════════════════════

def test_adapter_uses_correct_capabilities():
    """D1+D3: Adapter 根据模型名自动选择正确的 capabilities"""
    pro = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-pro", api_key="sk-test"))
    assert pro.capabilities.requires_tool_call_reasoning is True

    flash = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-flash", api_key="sk-test"))
    assert flash.capabilities.requires_tool_call_reasoning is False


if __name__ == "__main__":
    import traceback

    tests = [
        ("test_model_capabilities_flash", test_model_capabilities_flash),
        ("test_model_capabilities_pro", test_model_capabilities_pro),
        ("test_model_capabilities_reasoner", test_model_capabilities_reasoner),
        ("test_model_capabilities_fuzzy_match", test_model_capabilities_fuzzy_match),
        ("test_requires_reasoning_echo", test_requires_reasoning_echo),
        ("test_build_request_pro_includes_reasoning", test_build_request_pro_includes_reasoning),
        ("test_build_request_flash_no_reasoning", test_build_request_flash_no_reasoning),
        ("test_build_request_thinking_type", test_build_request_thinking_type),
        ("test_build_request_reasoning_effort", test_build_request_reasoning_effort),
        ("test_sanitize_tool_pairing_clean", test_sanitize_tool_pairing_clean),
        ("test_sanitize_tool_pairing_orphan", test_sanitize_tool_pairing_orphan),
        ("test_count_tokens", test_count_tokens),
        ("test_cache_shape_capture", test_cache_shape_capture),
        ("test_cache_shape_deterministic", test_cache_shape_deterministic),
        ("test_cache_shape_different_system", test_cache_shape_different_system),
        ("test_cache_shape_different_tools", test_cache_shape_different_tools),
        ("test_cache_shape_tool_order_invariant", test_cache_shape_tool_order_invariant),
        ("test_cache_diagnostics_hit", test_cache_diagnostics_hit),
        ("test_cache_diagnostics_miss_system", test_cache_diagnostics_miss_system),
        ("test_cache_diagnostics_miss_tools", test_cache_diagnostics_miss_tools),
        ("test_cache_stats", test_cache_stats),
        ("test_validate_injection_point", test_validate_injection_point),
        ("test_tool_registry_sorted_schemas", test_tool_registry_sorted_schemas),
        ("test_tool_registry_count", test_tool_registry_count),
        ("test_adapter_uses_correct_capabilities", test_adapter_uses_correct_capabilities),
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✅ {name}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'🏆' if failed == 0 else '⚠️'}  DeepSeek: {passed}/{passed + failed} passed")
    sys.exit(failed)


def test_normalize_tool_calls_nested_to_flat():
    """D1: API 原始嵌套格式 → 扁平格式 (round-trip 一致性)"""
    from src.deepseek.api_adapter import _normalize_tool_calls

    raw = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "北京"}'},
        }
    ]
    norm = _normalize_tool_calls(raw)
    assert norm[0]["name"] == "get_weather"
    assert norm[0]["arguments"] == '{"city": "北京"}'
    assert norm[0]["id"] == "call_abc"
    assert "function" not in norm[0]


def test_build_request_round_trip_normalized_tool_calls():
    """D1: 归一化后的 tool_calls 可安全回传 (不再 KeyError 'name')"""
    from src.deepseek.api_adapter import DeepSeekAdapter, _normalize_tool_calls

    adapter = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-flash"))
    raw = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "北京"}'},
        }
    ]
    norm = _normalize_tool_calls(raw)
    history = [
        ModelMessage(role="user", content="北京天气?"),
        ModelMessage(role="assistant", content=None, tool_calls=norm),
        ModelMessage(role="tool", content="{\"temp\":28}", tool_call_id="call_abc"),
    ]
    body = adapter._build_request_body(history, tools=None, temperature=0.7, max_tokens=200)
    # assistant 消息中的 tool_calls 序列化无异常
    assistant = next(m for m in body["messages"] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["function"]["name"] == "get_weather"


def test_build_request_pro_echoes_reasoning_content():
    """D1: Pro 模型 assistant tool_calls 必须携带 reasoning_content 回传"""
    from src.deepseek.api_adapter import DeepSeekAdapter

    adapter = DeepSeekAdapter(DeepSeekConfig(model="deepseek-v4-pro"))
    history = [
        ModelMessage(role="user", content="列出文件"),
        ModelMessage(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "name": "list_files", "arguments": {"path": "/home"}}],
            reasoning_content="需要调用工具列出 /home 下文件",
        ),
        ModelMessage(role="tool", content="[\"a.txt\"]", tool_call_id="call_1"),
    ]
    body = adapter._build_request_body(history, tools=None, temperature=0.7, max_tokens=300)
    asst = next(m for m in body["messages"] if m["role"] == "assistant")
    assert asst.get("reasoning_content") == "需要调用工具列出 /home 下文件"


def test_model_response_has_reasoning_content():
    """D1: ModelResponse 支持 reasoning_content 字段（真实 API 捕获）"""
    from src.model_adapter.base import ModelResponse

    resp = ModelResponse(content="16", reasoning_content="7+9=16")
    assert resp.reasoning_content == "7+9=16"
