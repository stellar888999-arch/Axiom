"""
Repair Pipeline 测试 — R1 Scavenger / R2 Flatten / R3 Truncation / R4 StormBreaker

覆盖:
- R1: DSML 标签提取 / 裸 JSON 提取 / has_forgotten_calls / extract_and_convert
- R2: should_flatten / flatten + unflatten roundtrip / description 生成
- R3: 截断检测 (light/moderate/severe) / brace 修复 / continuation 构建
- R4: 三层检测 (text/behavior/semantic) / 抑制 / snapshot 往返
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.repair.scavenger import Scavenger, ScavengedCall
from src.repair.flatten import SchemaFlattener, FlattenConfig
from src.repair.truncation import (
    TruncationFixer,
    TruncationResult,
    TruncationSeverity,
)
from src.repair.storm_breaker import (
    StormBreaker,
    CallRecord,
    StormSignal,
    _args_similarity,
    _extract_target_file,
    _normalize_args_signature,
)


# ═══════════════════════════════════════════════════════════════
# R1: Scavenger — reasoning_content 扫描
# ═══════════════════════════════════════════════════════════════

def test_scavenger_dsml_tool_call():
    """R1: DSML <tool_call> 标签提取 — 高置信度"""
    reasoning = (
        'I need to run a command. '
        '<tool_call>{"name": "bash", "arguments": {"command": "ls -la"}}</tool_call>'
    )
    results = Scavenger.scan(reasoning)
    assert len(results) >= 1, f"Expected at least 1 DSML call, got {len(results)}"
    call = results[0]
    assert call.name == "bash"
    assert call.arguments == {"command": "ls -la"}
    assert call.confidence >= 0.90
    assert "dsml" in call.source


def test_scavenger_dsml_function_call():
    """R1: DSML <function_call> 标签提取"""
    reasoning = (
        'I will call the git tool. '
        '<function_call>{"name": "git", "arguments": {"command": "status"}}</function_call>'
    )
    results = Scavenger.scan(reasoning)
    assert len(results) >= 1
    assert results[0].name == "git"
    assert results[0].arguments == {"command": "status"}


def test_scavenger_dsml_tool_tag():
    """R1: DSML <tool> 标签提取"""
    reasoning = '<tool>{"name": "python", "arguments": {"script": "print(1)"}}</tool>'
    results = Scavenger.scan(reasoning)
    assert len(results) >= 1
    assert results[0].name == "python"


def test_scavenger_bare_json():
    """R1: 裸 JSON 块提取 — 中置信度"""
    reasoning = (
        'I think I should use the bash tool now. '
        '{"name": "bash", "arguments": {"command": "echo hello"}} '
        'This will output the greeting.'
    )
    results = Scavenger.scan(reasoning)
    assert len(results) >= 1, f"Expected bare JSON extraction, got {len(results)}"
    call = results[0]
    assert call.name == "bash"
    assert call.arguments == {"command": "echo hello"}
    assert 0.60 <= call.confidence <= 0.85


def test_scavenger_empty_reasoning():
    """R1: 空 reasoning → 空结果"""
    assert Scavenger.scan("") == []
    assert Scavenger.scan(None) == []


def test_scavenger_has_forgotten_calls_true():
    """R1: has_forgotten_calls — reasoning 中有工具意图但无 tool_calls"""
    reasoning = "I will call the bash tool to list files."
    assert Scavenger.has_forgotten_calls(
        tool_calls=None,
        reasoning_content=reasoning,
    ) is True


def test_scavenger_has_forgotten_calls_false():
    """R1: has_forgotten_calls — 已有 tool_calls → 不需要 scavenge"""
    assert Scavenger.has_forgotten_calls(
        tool_calls=[{"id": "1", "name": "bash", "arguments": {}}],
        reasoning_content="I will call bash",
    ) is False


def test_scavenger_extract_and_convert():
    """R1: 一站式扫描 + 转换"""
    reasoning = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
    tool_calls = Scavenger.extract_and_convert(reasoning)
    assert len(tool_calls) >= 1
    assert tool_calls[0]["name"] == "bash"
    assert tool_calls[0]["arguments"] == {"command": "ls"}
    assert tool_calls[0]["id"].startswith("scavenged_")


def test_scavenger_dsml_wrapped_no_duplicate():
    """审计修复: DSML 包裹的 JSON 不应被裸 JSON 二次命中 → 同一调用只提取一次"""
    reasoning = (
        '<tool_call>{"name": "bash", "arguments": {"command": "ls -la"}}</tool_call>'
    )
    results = Scavenger.scan(reasoning)
    # 曾复现: dsml:tool_call + json_block 两条相同 (name, arguments)
    assert len(results) == 1, (
        f"Expected dedup to 1, got {len(results)}: {[(c.name, c.source) for c in results]}"
    )
    assert results[0].source.startswith("dsml")
    assert results[0].arguments == {"command": "ls -la"}

    calls = Scavenger.extract_and_convert(reasoning)
    assert len(calls) == 1


def test_scavenger_multiple_calls():
    """R1: 多个工具调用在一次推理中"""
    reasoning = (
        '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>\n'
        '<tool_call>{"name": "git", "arguments": {"command": "status"}}</tool_call>'
    )
    results = Scavenger.scan(reasoning)
    assert len(results) >= 2


def test_scavenger_bogus_json_filtered():
    """R1: 非工具 JSON 不应被提取"""
    reasoning = '{"user": "alice", "age": 30}'  # 没有 "name" + "arguments" 键
    results = Scavenger.scan(reasoning)
    # 可能不会提取，或者被 _looks_like_tool_name 过滤
    tool_calls = Scavenger.extract_and_convert(reasoning)
    assert len(tool_calls) == 0


# ═══════════════════════════════════════════════════════════════
# R2: Flatten — 深嵌套 Schema 扁平化
# ═══════════════════════════════════════════════════════════════

DEEP_SCHEMA = {
    "type": "object",
    "properties": {
        "position": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {"type": "string"},
                    },
                },
            },
        },
        "size": {
            "type": "object",
            "properties": {
                "w": {"type": "integer"},
                "h": {"type": "integer"},
            },
        },
        "name": {"type": "string"},
    },
    "required": ["position", "name"],
}

FLAT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "size": {
            "type": "object",
            "properties": {
                "w": {"type": "integer"},
                "h": {"type": "integer"},
            },
        },
    },
}


def test_flatten_should_flatten_deep():
    """R2: depth > 2 → 需要扁平化"""
    assert SchemaFlattener.should_flatten(DEEP_SCHEMA) is True


def test_flatten_should_flatten_many_params():
    """R2: 参数过多 (>10) → 需要扁平化"""
    many_props = {f"param_{i}": {"type": "string"} for i in range(15)}
    schema = {"type": "object", "properties": many_props}
    assert SchemaFlattener.should_flatten(schema) is True


def test_flatten_should_not_flatten_flat():
    """R2: 浅层 schema → 不需要扁平化"""
    assert SchemaFlattener.should_flatten(FLAT_SCHEMA) is False


def test_flatten_deep_schema():
    """R2: 嵌套 schema → 平铺为点号表示法"""
    result = SchemaFlattener.flatten(DEEP_SCHEMA)
    props = result["properties"]

    # 顶层简单字段保留
    assert "name" in props

    # 嵌套展开
    assert "position.x" in props, f"Expected position.x in {list(props.keys())}"
    assert "position.y" in props
    assert "position.z.value" in props
    assert "position.z.unit" in props
    assert "size.w" in props
    assert "size.h" in props

    # description 标注了嵌套路径
    assert "nested under" in props["position.x"]["description"]


def test_flatten_unflatten_roundtrip():
    """R2: 扁平化 → 反扁平化 → 还原嵌套结构"""
    flat_schema = SchemaFlattener.flatten(DEEP_SCHEMA)

    flat_args = {
        "name": "test_obj",
        "position.x": 10.0,
        "position.y": 20.0,
        "position.z.value": 5.0,
        "position.z.unit": "meters",
        "size.w": 100,
        "size.h": 200,
    }

    nested = SchemaFlattener.unflatten(flat_args, DEEP_SCHEMA)

    assert nested["name"] == "test_obj"
    assert nested["position"]["x"] == 10.0
    assert nested["position"]["y"] == 20.0
    assert nested["position"]["z"]["value"] == 5.0
    assert nested["position"]["z"]["unit"] == "meters"
    assert nested["size"]["w"] == 100
    assert nested["size"]["h"] == 200


def test_flatten_description():
    """R2: 生成扁平化描述文本"""
    desc = SchemaFlattener.flatten_description(DEEP_SCHEMA)
    assert "position.x" in desc
    assert "position.y" in desc
    assert "dot-notation" in desc.lower() or "nested" in desc.lower()
    assert "[REQUIRED]" in desc  # position + name are required


def test_flatten_extract_keys():
    """R2: 提取扁平化后的键名列表"""
    keys = SchemaFlattener.extract_flat_schema_keys(DEEP_SCHEMA)
    assert "name" in keys
    assert "position.x" in keys
    assert "position.z.value" in keys


def test_flatten_custom_separator():
    """R2: 自定义分隔符"""
    config = FlattenConfig(separator="__")
    result = SchemaFlattener.flatten(DEEP_SCHEMA, config)
    props = result["properties"]
    assert "position__x" in props, f"Expected position__x with custom separator, got {list(props.keys())}"
    assert "position__z__value" in props


def test_flatten_unflatten_shallow():
    """R2: 浅层 args 反扁平化 → 直接返回"""
    args = {"name": "hello", "value": 42}
    result = SchemaFlattener.unflatten(args, FLAT_SCHEMA)
    assert result == args


# ═══════════════════════════════════════════════════════════════
# R3: Truncation — JSON 截断检测 + 修复
# ═══════════════════════════════════════════════════════════════

def test_truncation_complete_json():
    """R3: 完整 JSON + finish_reason=stop → NONE"""
    result = TruncationFixer.detect('{"command": "ls -la"}', finish_reason="stop")
    assert result.severity == TruncationSeverity.NONE
    assert result.is_truncated is False
    assert result.fixed_args == {"command": "ls -la"}


def test_truncation_hard_signal_length():
    """R3: finish_reason=length → 硬信号（即使 JSON 刚好完整）"""
    result = TruncationFixer.detect('{"command": "ls"}', finish_reason="length")
    assert result.is_truncated is False or result.finish_reason_signal == "length"


def test_truncation_missing_brace_light():
    """R3: 缺少 1 个 } → LIGHT，可修复"""
    truncated = '{"command": "ls", "args": {"verbose": true}'
    result = TruncationFixer.detect(truncated, finish_reason="length")
    assert result.is_truncated is True
    assert result.severity in (TruncationSeverity.LIGHT, TruncationSeverity.MODERATE)
    assert result.fixed_json is not None
    # 修复后应该能解析
    assert result.fixed_args is not None
    assert result.fixed_args["command"] == "ls"


def test_truncation_missing_bracket():
    """R3: 缺少 ] → 可修复"""
    truncated = '{"items": ["a", "b"'
    result = TruncationFixer.detect(truncated, finish_reason="length")
    assert result.is_truncated is True
    assert result.fixed_args is not None
    assert result.fixed_args["items"] == ["a", "b"]


def test_truncation_unclosed_string():
    """R3: 字符串值未闭合 → 可修复"""
    truncated = '{"path": "/home/user'
    result = TruncationFixer.detect(truncated, finish_reason="length")
    assert result.is_truncated is True
    # 至少修复了引号
    assert result.fixed_json is not None


def test_truncation_severe():
    """R3: 严重截断 (>50% 结构缺失) → SEVERE, needs continuation"""
    truncated = '{"train": {"dataset": {"path": "/data", "batch'
    result = TruncationFixer.detect(truncated, finish_reason="length")
    assert result.is_truncated is True
    assert result.severity == TruncationSeverity.SEVERE
    assert result.needs_continuation is True
    assert result.fixed_args is None  # 修复失败


def test_truncation_build_continuation():
    """R3: 构建 continuation 请求"""
    truncated = '{"train": {"dataset": {"path":'
    result = TruncationFixer.detect(truncated, finish_reason="length")
    continuation = TruncationFixer.build_continuation_request(result, tool_name="bash")
    assert "truncated" in continuation.lower()
    assert "bash" in continuation


def test_truncation_brace_balance():
    """R3: 括号平衡检查"""
    # 平衡
    balanced = '{"a": 1, "b": [1, 2, 3]}'
    balance = TruncationFixer._check_brace_balance(balanced)
    assert balance["balanced"] is True

    # 不平衡
    unbalanced = '{"a": 1, "b": [1, 2, 3'
    balance = TruncationFixer._check_brace_balance(unbalanced)
    assert balance["balanced"] is False
    assert balance["unclosed_brackets"] >= 1 or len(balance["stack"]) > 0


def test_truncation_reasoning_reserve():
    """R3: 推理模型 max_tokens 预留估算"""
    reserve = TruncationFixer.estimate_reasoning_reserve(200)
    assert reserve >= 200
    assert reserve >= 600  # 200 × 3 = 600 minimum


def test_truncation_moderate():
    """R3: 中等截断 (70-90% 完整) → MODERATE"""
    truncated = '{"train": {"dataset": {"path": "/data", "batch_size": 32}'
    result = TruncationFixer.detect(truncated, finish_reason="length")
    assert result.is_truncated is True
    assert result.severity in (TruncationSeverity.LIGHT, TruncationSeverity.MODERATE)


# ═══════════════════════════════════════════════════════════════
# R4: StormBreaker — 重复调用检测
# ═══════════════════════════════════════════════════════════════

def test_storm_breaker_text_layer_identical():
    """R4: 相同工具 + 相同参数 3 次 → 文本层检测"""
    breaker = StormBreaker(window_size=6, repeat_threshold=3, similarity_threshold=0.85)

    for _ in range(3):
        breaker.record(CallRecord(
            tool_name="bash",
            arguments={"command": "ls -la"},
        ))

    signal = breaker.check()
    assert signal.detected is True
    assert signal.level == "text"
    assert "bash" in signal.pattern_description


def test_storm_breaker_text_layer_similar():
    """R4: 相似但非完全相同的参数 → 文本层检测 (similarity > threshold)"""
    breaker = StormBreaker(window_size=6, repeat_threshold=3, similarity_threshold=0.85)

    # 数值微小变化 → 高相似度
    variants = [
        {"learning_rate": 0.01, "batch_size": 32},
        {"learning_rate": 0.0102, "batch_size": 32},
        {"learning_rate": 0.0105, "batch_size": 32},
    ]
    for args in variants:
        breaker.record(CallRecord(tool_name="python", arguments=args))

    signal = breaker.check()
    assert signal.detected is True, f"Expected text storm, got {signal}"
    assert signal.level == "text"


def test_storm_breaker_different_tools_no_storm():
    """R4: 不同工具 → 不检测"""
    breaker = StormBreaker(window_size=6, repeat_threshold=3)

    breaker.record(CallRecord(tool_name="bash", arguments={"command": "ls"}))
    breaker.record(CallRecord(tool_name="git", arguments={"command": "status"}))
    breaker.record(CallRecord(tool_name="python", arguments={"script": "print(1)"}))

    signal = breaker.check()
    assert signal.detected is False


def test_storm_breaker_behavior_layer():
    """R4: 同一文件反复操作，结果无变化 → 行为层检测"""
    breaker = StormBreaker(window_size=6, repeat_threshold=3)

    # 相同文件、相同结果，但参数不同（避免文本层先触发）
    breaker.record(CallRecord(
        tool_name="edit",
        arguments={"file": "/src/main.py", "operation": "refactor_x"},
        result_summary="failed: syntax error",
    ))
    breaker.record(CallRecord(
        tool_name="edit",
        arguments={"file": "/src/main.py", "operation": "add_imports"},
        result_summary="failed: syntax error",
    ))
    breaker.record(CallRecord(
        tool_name="edit",
        arguments={"file": "/src/main.py", "operation": "fix_indent"},
        result_summary="failed: syntax error",
    ))
    breaker.record(CallRecord(
        tool_name="edit",
        arguments={"file": "/src/main.py", "operation": "rename_vars"},
        result_summary="failed: syntax error",
    ))

    signal = breaker.check()
    assert signal.detected is True, f"Expected storm detected, got {signal}"
    assert signal.level == "behavior", f"Expected behavior level, got {signal.level}"


def test_storm_breaker_semantic_layer():
    """R4: agent 连续"我试试 X" → 语义层检测"""
    breaker = StormBreaker(window_size=6, repeat_threshold=3, context_window=4)

    # 用不同工具名避免文本层先触发
    breaker.record(CallRecord(
        tool_name="edit_lr",
        arguments={"lr": 0.01, "script": "train.py"},
        context_snippet="I'll try increasing the learning rate to 0.01",
    ))
    breaker.record(CallRecord(
        tool_name="edit_config",
        arguments={"lr": 0.005, "config": "train.yaml"},
        context_snippet="I'll try increasing the learning rate to 0.005",
    ))
    breaker.record(CallRecord(
        tool_name="update_hparams",
        arguments={"lr": 0.001, "file": "hparams.json"},
        context_snippet="I'll try adjusting the learning rate to 0.001",
    ))

    signal = breaker.check()
    # semantic detection depends on context_window and phrase similarity
    # With 3 "I'll try" variants at 0.7 threshold, should detect
    assert signal.detected is True, f"Expected semantic detection, got {signal}"
    assert signal.level == "semantic"


def test_storm_breaker_below_threshold():
    """R4: 重复次数不足 → 不触发"""
    breaker = StormBreaker(window_size=6, repeat_threshold=3)

    breaker.record(CallRecord(tool_name="bash", arguments={"command": "ls"}))
    breaker.record(CallRecord(tool_name="bash", arguments={"command": "ls"}))

    signal = breaker.check()
    assert signal.detected is False


def test_storm_breaker_suppress():
    """R4: 抑制机制"""
    breaker = StormBreaker()

    breaker.suppress("bash", {"command": "ls"})
    assert breaker.is_suppressed("bash", {"command": "ls"}) is True
    assert breaker.is_suppressed("bash", {"command": "pwd"}) is False

    breaker.clear_suppressed()
    assert breaker.is_suppressed("bash", {"command": "ls"}) is False


def test_storm_breaker_snapshot_restore():
    """R4: snapshot/restore 往返"""
    breaker = StormBreaker()
    breaker.record(CallRecord(
        tool_name="bash",
        arguments={"command": "ls"},
        task_id="task_1",
        result_summary="success",
    ))
    breaker.suppress("bash", {"command": "ls"})

    state = breaker.snapshot()
    assert len(state["history"]) == 1
    assert len(state["suppressed"]) == 1

    # 新 breaker 恢复
    new_breaker = StormBreaker()
    new_breaker.restore(state)
    assert len(new_breaker._history) == 1
    assert new_breaker._history[0].tool_name == "bash"
    assert new_breaker._history[0].task_id == "task_1"
    assert new_breaker.is_suppressed("bash", {"command": "ls"}) is True


def test_storm_breaker_reset():
    """R4: reset 清除所有状态"""
    breaker = StormBreaker()
    breaker.record(CallRecord(tool_name="bash", arguments={"command": "ls"}))
    breaker.suppress("bash", {"command": "ls"})

    breaker.reset()
    assert len(breaker._history) == 0
    assert len(breaker._suppressed_calls) == 0


def test_storm_breaker_reflection_text():
    """R4: 文本层反思 prompt 包含禁止指令"""
    signal = StormSignal(
        detected=True,
        level="text",
        pattern_description="Tool `bash` called 3 times with identical args",
        repeated_calls=[CallRecord(tool_name="bash", arguments={"command": "ls"})] * 3,
        similarity_score=1.0,
        suggested_action="suppress:bash",
    )
    breaker = StormBreaker()
    prompt = breaker.build_reflection_prompt(signal)
    assert "bash" in prompt
    assert "DO NOT" in prompt or "different" in prompt.lower()


def test_storm_breaker_reflection_semantic():
    """R4: 语义层反思 prompt 包含强制换约束"""
    signal = StormSignal(
        detected=True,
        level="semantic",
        pattern_description="learning rate tuning loop",
        repeated_calls=[],
        similarity_score=0.75,
        suggested_action="inject_reflection",
    )
    breaker = StormBreaker()
    prompt = breaker.build_reflection_prompt(signal)
    assert "BANNED" in prompt or "different" in prompt.lower()


# ═══════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════

def test_args_similarity_identical():
    """args_similarity: 相同参数 → 1.0"""
    assert _args_similarity({"a": 1, "b": 2}, {"a": 1, "b": 2}) == 1.0


def test_args_similarity_different():
    """args_similarity: 完全不同参数 → 0.0"""
    assert _args_similarity({"a": 1}, {"x": 99}) < 0.5


def test_args_similarity_numeric_tolerance():
    """args_similarity: 数值 ±5% → 部分匹配"""
    sim = _args_similarity({"lr": 0.010}, {"lr": 0.0102})
    assert sim > 0.7, f"Numeric tolerance should give high similarity, got {sim}"


def test_extract_target_file():
    """extract_target_file: 从参数中提取文件路径"""
    assert _extract_target_file({"file": "/home/user/main.py"}) == "/home/user/main.py"
    assert _extract_target_file({"path": "/etc/config.yaml"}) == "/etc/config.yaml"
    assert _extract_target_file({"file_path": "src/app.py"}) == "src/app.py"
    assert _extract_target_file({"command": "ls"}) == ""


def test_normalize_args_signature():
    """normalize_args_signature: 参数签名确定性（排序无关）"""
    sig1 = _normalize_args_signature({"b": 2, "a": 1})
    sig2 = _normalize_args_signature({"a": 1, "b": 2})
    assert sig1 == sig2, "Signature must be order-invariant"


def test_record_result_updates_match():
    """R4: record_result 更新最近匹配调用的结果"""
    breaker = StormBreaker()
    breaker.record(CallRecord(tool_name="bash", arguments={"command": "ls"}))
    breaker.record_result("bash", {"command": "ls"}, {"success": True})

    assert breaker._history[0].result_summary == "success"


if __name__ == "__main__":
    import traceback

    tests = [
        # R1: Scavenger (10 tests)
        ("test_scavenger_dsml_tool_call", test_scavenger_dsml_tool_call),
        ("test_scavenger_dsml_function_call", test_scavenger_dsml_function_call),
        ("test_scavenger_dsml_tool_tag", test_scavenger_dsml_tool_tag),
        ("test_scavenger_bare_json", test_scavenger_bare_json),
        ("test_scavenger_empty_reasoning", test_scavenger_empty_reasoning),
        ("test_scavenger_has_forgotten_calls_true", test_scavenger_has_forgotten_calls_true),
        ("test_scavenger_has_forgotten_calls_false", test_scavenger_has_forgotten_calls_false),
        ("test_scavenger_extract_and_convert", test_scavenger_extract_and_convert),
        ("test_scavenger_multiple_calls", test_scavenger_multiple_calls),
        ("test_scavenger_dsml_wrapped_no_duplicate", test_scavenger_dsml_wrapped_no_duplicate),
        ("test_scavenger_bogus_json_filtered", test_scavenger_bogus_json_filtered),

        # R2: Flatten (9 tests)
        ("test_flatten_should_flatten_deep", test_flatten_should_flatten_deep),
        ("test_flatten_should_flatten_many_params", test_flatten_should_flatten_many_params),
        ("test_flatten_should_not_flatten_flat", test_flatten_should_not_flatten_flat),
        ("test_flatten_deep_schema", test_flatten_deep_schema),
        ("test_flatten_unflatten_roundtrip", test_flatten_unflatten_roundtrip),
        ("test_flatten_description", test_flatten_description),
        ("test_flatten_extract_keys", test_flatten_extract_keys),
        ("test_flatten_custom_separator", test_flatten_custom_separator),
        ("test_flatten_unflatten_shallow", test_flatten_unflatten_shallow),

        # R3: Truncation (10 tests)
        ("test_truncation_complete_json", test_truncation_complete_json),
        ("test_truncation_hard_signal_length", test_truncation_hard_signal_length),
        ("test_truncation_missing_brace_light", test_truncation_missing_brace_light),
        ("test_truncation_missing_bracket", test_truncation_missing_bracket),
        ("test_truncation_unclosed_string", test_truncation_unclosed_string),
        ("test_truncation_severe", test_truncation_severe),
        ("test_truncation_build_continuation", test_truncation_build_continuation),
        ("test_truncation_brace_balance", test_truncation_brace_balance),
        ("test_truncation_reasoning_reserve", test_truncation_reasoning_reserve),
        ("test_truncation_moderate", test_truncation_moderate),

        # R4: StormBreaker (12 tests)
        ("test_storm_breaker_text_layer_identical", test_storm_breaker_text_layer_identical),
        ("test_storm_breaker_text_layer_similar", test_storm_breaker_text_layer_similar),
        ("test_storm_breaker_different_tools_no_storm", test_storm_breaker_different_tools_no_storm),
        ("test_storm_breaker_behavior_layer", test_storm_breaker_behavior_layer),
        ("test_storm_breaker_semantic_layer", test_storm_breaker_semantic_layer),
        ("test_storm_breaker_below_threshold", test_storm_breaker_below_threshold),
        ("test_storm_breaker_suppress", test_storm_breaker_suppress),
        ("test_storm_breaker_snapshot_restore", test_storm_breaker_snapshot_restore),
        ("test_storm_breaker_reset", test_storm_breaker_reset),
        ("test_storm_breaker_reflection_text", test_storm_breaker_reflection_text),
        ("test_storm_breaker_reflection_semantic", test_storm_breaker_reflection_semantic),
        ("test_record_result_updates_match", test_record_result_updates_match),

        # 辅助函数 (4 tests)
        ("test_args_similarity_identical", test_args_similarity_identical),
        ("test_args_similarity_different", test_args_similarity_different),
        ("test_args_similarity_numeric_tolerance", test_args_similarity_numeric_tolerance),
        ("test_extract_target_file", test_extract_target_file),
        ("test_normalize_args_signature", test_normalize_args_signature),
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

    print(f"\n{'🏆' if failed == 0 else '⚠️'}  Repair Pipeline: {passed}/{passed + failed} passed")
    sys.exit(failed)
