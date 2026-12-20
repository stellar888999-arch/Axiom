"""DeepSeek Service — 38 审计 A5+A2 接线测试 (Adapter 接生产流 + Repair R1/R3 热路径)"""
import os
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model_adapter.base import ModelResponse
from src.deepseek.service import (
    DeepSeekService, apply_repair, _parse_review,
)
from src.repair.scavenger import Scavenger


# ── Stub Adapter — 不打真实 API ─────────────────────────────

class StubAdapter:
    """chat() 返回预置响应的假 adapter。"""

    def __init__(self, response: ModelResponse):
        self._resp = response
        self.calls = []

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=4096):
        self.calls.append(messages)
        return self._resp


def _resp(content="", tool_calls=None, finish_reason="stop", reasoning=None):
    return ModelResponse(content=content, tool_calls=tool_calls,
                         finish_reason=finish_reason, reasoning_content=reasoning)


def _restore_env(saved):
    """恢复 DEEPSEEK_API_KEY 原值（None = 原本不存在 → 删除）。"""
    if saved is None:
        os.environ.pop("DEEPSEEK_API_KEY", None)
    else:
        os.environ["DEEPSEEK_API_KEY"] = saved


# ═══════════════════════════════════════════════════════════
# R1 Scavenger 热路径
# ═══════════════════════════════════════════════════════════

def test_apply_repair_scavenger_recovers_tool_call():
    """R1: tool_calls 空 + reasoning 有工具意图 → 捞回 tool_call"""
    resp = _resp(
        content="I will use the bash tool to list files.",
        tool_calls=None,
        reasoning="Let me call the tool <tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>",
    )
    out = apply_repair(resp)
    assert out.tool_calls and len(out.tool_calls) == 1
    assert out.tool_calls[0]["name"] == "bash"
    assert out.tool_calls[0]["arguments"] == {"command": "ls"}


def test_apply_repair_no_scavenge_when_tool_calls_present():
    """R1: 已有 tool_calls → 不捞回"""
    resp = _resp(content="calling now", tool_calls=[{"id": "1", "name": "git", "arguments": {}}],
                 reasoning="I will call the git tool")
    out = apply_repair(resp)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0]["name"] == "git"  # 未被 reasoning 里的重复覆盖


# ═══════════════════════════════════════════════════════════
# R3 Truncation 热路径
# ═══════════════════════════════════════════════════════════

def test_apply_repair_truncated_tool_call_args():
    """R3: tool_call arguments 是截断 JSON → 修复"""
    resp = _resp(
        content="",
        tool_calls=[{"id": "1", "name": "python", "arguments": '{"script": "print(1)", "extra": {"a": 1}'}],
        finish_reason="length",
    )
    out = apply_repair(resp)
    fixed = out.tool_calls[0]["arguments"]
    assert isinstance(fixed, dict)
    assert fixed.get("script") == "print(1)"


def test_apply_repair_truncated_content_json():
    """R3: content 是截断 JSON 且 finish_reason=length → content 修复"""
    resp = _resp(content='I need: ```json {"train": {"batch": 32}', finish_reason="length")
    out = apply_repair(resp)
    assert "batch" in out.content


def test_apply_repair_complete_unchanged():
    """完整响应 → 原样返回"""
    resp = _resp(content="hello", finish_reason="stop")
    out = apply_repair(resp)
    assert out.content == "hello"
    assert out.tool_calls is None


# ═══════════════════════════════════════════════════════════
# DeepSeekService — Adapter 接生产流
# ═══════════════════════════════════════════════════════════

def test_service_complete_runs_adapter_with_repair():
    """complete() 调用 adapter.chat + 输出端 Repair"""
    adapter = StubAdapter(_resp(content="ok"))
    svc = DeepSeekService(adapter=adapter)
    out = svc.complete([])
    assert len(adapter.calls) == 1
    assert out.content == "ok"


def test_service_available_without_key(monkeypatch):
    """无 key（含 auth.json 回退被禁用）→ 服务不可用（评审回退确定性）。

    2026-08-05: env_loader 现在会从 OpenCode auth.json 回退 key — 测试需禁用回退源
    (mock _deepseek_key_from_opencode_auth → None) 才能模拟"真无 key"。
    """
    saved = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = ""
    monkeypatch.setattr("src.env_loader._deepseek_key_from_opencode_auth",
                        lambda: None)

    #   配置, 否则生产 state/providers.json 有 key → 误判可用
    monkeypatch.setattr("src.server.provider_store.ProviderStore.active",
                        lambda self: None)
    try:
        assert DeepSeekService.available() is False
    finally:
        _restore_env(saved)


# ═══════════════════════════════════════════════════════════
# ReviewPanel reasoner (23) — DeepSeek 版
# ═══════════════════════════════════════════════════════════

def test_make_reasoner_falls_back_without_key(monkeypatch):
    """空 key（含 auth.json 回退被禁用）→ reasoner 走 fallback（确定性）"""
    saved = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = ""
    monkeypatch.setattr("src.env_loader._deepseek_key_from_opencode_auth",
                        lambda: None)

    monkeypatch.setattr("src.server.provider_store.ProviderStore.active",
                        lambda self: None)
    try:
        svc = DeepSeekService(adapter=StubAdapter(_resp(content="")))
        reasoner = svc.make_reasoner(fallback=lambda *a, **k: {"conclusion": "reject", "citation": "", "note": "fallback"})
        out = reasoner("r1", {"content": "x"}, [], 1)
        assert out["conclusion"] == "reject"
        assert out["note"] == "fallback"
    finally:
        _restore_env(saved)


def test_make_reasoner_falls_back_on_api_error():
    """DeepSeek 调用抛错 → reasoner 回退 fallback（生产健壮性）"""
    class _ErrAdapter:
        def chat(self, *a, **k):
            raise RuntimeError("api down")
    saved = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = "test-key"
    try:
        svc = DeepSeekService(adapter=_ErrAdapter())
        reasoner = svc.make_reasoner(fallback=lambda *a, **k: {"conclusion": "reject", "note": "fb"})
        out = reasoner("r1", {"content": "x"}, [], 1)
        assert out["conclusion"] == "reject"
        assert out["note"] == "fb"
    finally:
        _restore_env(saved)


def test_make_reasoner_parses_llm_review():
    """有 key + stub → reasoner 解析 LLM 的 pass 结论"""
    saved = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = "test-key"
    try:
        review_json = '{"conclusion": "pass", "citation": "kb-1", "note": "有 KB 佐证"}'
        svc = DeepSeekService(adapter=StubAdapter(_resp(content=review_json)))
        reasoner = svc.make_reasoner(fallback=lambda *a, **k: {"conclusion": "reject"})
        out = reasoner("r1", {"content": "经验"}, [{"id": "kb-1", "title": "t", "content": "c"}], 1)
        assert out["conclusion"] == "pass"
        assert out["citation"] == "kb-1"
    finally:
        if saved is None:
            os.environ.pop("DEEPSEEK_API_KEY", None)
        else:
            os.environ["DEEPSEEK_API_KEY"] = saved


# ═══════════════════════════════════════════════════════════
# _parse_review
# ═══════════════════════════════════════════════════════════

def test_parse_review_pass():
    out = _parse_review('{"conclusion": "pass", "citation": "kb-9", "note": "yes"}')
    assert out["conclusion"] == "pass"
    assert out["citation"] == "kb-9"


def test_parse_review_reject_and_keyword_fallback():
    assert _parse_review('{"conclusion": "reject"}')["conclusion"] == "reject"
    # 非 JSON → 关键词回退
    assert _parse_review("reject this")["conclusion"] == "reject"


# ═══════════════════════════════════════════════════════════
# R2 Flatten — ToolRegistry schema 生成端
# ═══════════════════════════════════════════════════════════

def test_tool_registry_schema_includes_parameters():
    """get_schemas_sorted 含 parameters（曾只有 name+description）"""
    from src.tools.base import ToolRegistry
    schemas = ToolRegistry.get_schemas_sorted()
    assert schemas
    assert all("parameters" in s for s in schemas)
    # 确定性排序
    names = [s["name"] for s in schemas]
    assert names == sorted(names)


def test_tool_registry_schema_flattens_deep():
    """R2: 深嵌套 schema → 点号扁平化"""
    from src.tools.base import ToolRegistry
    from src.tools.tool_spec import ToolSpec
    from src.repair.flatten import SchemaFlattener

    deep_schema = {
        "type": "object",
        "properties": {
            "position": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "object", "properties": {"value": {"type": "number"}}},
                },
            },
        },
        "required": ["position"],
    }
    assert SchemaFlattener.should_flatten(deep_schema) is True

    tool = _DeepSchemaTool()
    ToolRegistry._tools["_deep_schema_test"] = tool
    try:
        schemas = ToolRegistry.get_schemas_sorted()
        s = next(x for x in schemas if x["name"] == "_deep_schema_test")
        props = s["parameters"].get("properties", {})
        assert "position.x" in props, f"expected flattened keys, got {list(props.keys())}"
        assert "position.z.value" in props
    finally:
        ToolRegistry._tools.pop("_deep_schema_test", None)


def test_task_executor_failure_tracks_and_escalates():
    """R4: TaskExecutor._fail 用 StormBreaker — 重复失败 attempts 递增 + 反思升级 C"""
    from src.worker.task_executor import TaskExecutor

    ex = TaskExecutor(project_root=".", fail_repeat_threshold=2)

    class FakeWorker:
        id = "w1"
        template_id = "coding"
        name = "task-1"

    class FakeRegistry:
        def transition(self, *a, **k):
            pass

    events = []

    class FakeBus:
        def publish(self, evt):
            events.append(evt)

    worker = FakeWorker()
    payload = {"task_id": "t1", "title": "T", "description": "d"}
    bus = FakeBus()

    # 第一次失败: attempts=1, 反思 = 基础版
    # (2026-08-04: _fail 现在发 AGENT_FAILED + TASK_PHASE_COMPLETE 两个事件 — 双保险回写协作)
    ex._fail(worker, payload, FakeRegistry(), bus, "外部 agent 返回失败")
    failed_events = [e for e in events if e.type == "AGENT_FAILED"]
    assert len(events) == 2  # AGENT_FAILED + TASK_PHASE_COMPLETE
    assert any(e.type == "TASK_PHASE_COMPLETE" and e.payload["success"] is False for e in events)
    assert failed_events[0].payload["attempts"] == 1
    assert "R4 StormBreaker" not in failed_events[0].payload["reflection"]

    # 第二次失败 (同一任务): attempts=2, 反思升级为 C (禁止原样重试)
    ex._fail(worker, payload, FakeRegistry(), bus, "外部 agent 返回失败")
    failed_events2 = [e for e in events if e.type == "AGENT_FAILED"]
    assert failed_events2[1].payload["attempts"] == 2
    assert "R4 StormBreaker" in failed_events2[1].payload["reflection"]
    assert "禁止原样重试" in failed_events2[1].payload["reflection"]


def test_service_cache_shape_monitor_does_not_break_calls():
    """CacheShape 接线: 前缀变化告警不影响调用 (监控层)"""
    from src.model_adapter.base import ModelMessage, ToolSchema
    calls = {"n": 0}

    class _Stub:
        def chat(self, messages, tools=None, temperature=0.7, max_tokens=4096):
            calls["n"] += 1
            return _resp(content="ok")

    svc = DeepSeekService(adapter=_Stub())
    m1 = [ModelMessage(role="system", content="SYS"),
          ModelMessage(role="user", content="hi")]
    tools = [ToolSchema(name="t1", description="d", parameters={})]
    svc.complete(m1, tools=tools)
    svc.complete(m1, tools=tools)                       # 相同前缀 → 无告警
    svc.complete([ModelMessage(role="system", content="SYS2"),
                  ModelMessage(role="user", content="hi")], tools=tools)  # 变化 → 告警
    assert calls["n"] == 3  # 监控不影响真实调用


def test_provider_semaphore_caps_zen_free():
    """ 2026-08-13 限流应对: 每 provider 并发信号量 — free 模型严格串行, 其他大 cap。"""
    import threading
    from src.deepseek.service import _provider_sem, _PROVIDER_SEMS, _PROVIDER_SEMS_LOCK

    with _PROVIDER_SEMS_LOCK:
        _PROVIDER_SEMS.clear()  # 独立测试, 不污染其他用例
    assert _provider_sem("opencode_zen")._value == 1, "zen free 应 cap=1 (一个个处理)"
    assert _provider_sem("opencode_go")._value == 1, "go free 应 cap=1"
    assert _provider_sem("deepseek")._value == 20, "deepseek 应 cap=20"
    assert _provider_sem(None)._value == 20, "缺省 provider 应 cap=20"
    # 同一 provider → 同一信号量实例 (全局共享)
    assert _provider_sem("opencode_zen") is _provider_sem("opencode_zen")

    # 并发峰值 ≤ cap
    sem = _provider_sem("opencode_zen")
    current, peak, lock = [0], [0], threading.Lock()
    def worker():
        with sem:
            with lock:
                current[0] += 1
                peak[0] = max(peak[0], current[0])
            import time; time.sleep(0.05)
            with lock:
                current[0] -= 1
    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert peak[0] <= 1, f"zen 峰值并发应 ≤1 (串行), 实际 {peak[0]}"


class _DeepSchemaTool:
    """深嵌套 schema 的最小假工具（只测 schema 生成，不注册执行）。"""

    name = "_deep_schema_test"
    description = "deep schema test"
    spec = None

    def __init__(self):
        from src.tools.tool_spec import ToolSpec
        self.spec = ToolSpec(
            name=self.name,
            description=self.description,
            capability="test",
            category="analysis",
            input_schema={
                "type": "object",
                "properties": {
                    "position": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "z": {"type": "object", "properties": {"value": {"type": "number"}}},
                        },
                    },
                },
                "required": ["position"],
            },
        )


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  ✅ {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'🏆' if failed == 0 else '⚠️'}  DeepSeekService: {passed}/{passed + failed} passed")
    sys.exit(failed)
