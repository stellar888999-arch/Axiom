"""
N1 Interaction Layer 测试 — protocol 两层类型系统 + executor 协作/权限 + loop 驱动。

覆盖:
  protocol  — StandardEvent 定义 + to_bus_event/from_bus_event 两层转换
  executor  — 协作工具 (delegate/report/request_manager/request_approval) → System Bus

  loop      — API Tool-Call Loop 驱动 (mock api_engine)
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.agent.permissions import PermissionMatrix
from src.interaction.protocol import (
    DOMAIN_TO_PROTOCOL,
    EventType,
    StandardEvent,
    from_bus_event,
    to_bus_event,
)
from src.interaction.executor import COLLAB_TOOL_ROLES, InteractionExecutor
from src.interaction.loop import InteractionLoop
from src.model_adapter.base import ModelMessage, ModelResponse


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    # core: main (STATIC_CORE) + coding/research (WORKER 池, mgr=main)
    reg.register_core("main", "主协调", manager_id="main")
    coding = reg.spawn_worker("coding", "代码手", manager_id="main")
    reg.transition(coding.id, AgentStatus.READY)
    return reg


@pytest.fixture
def executor(bus: SQLiteEventBus, registry: AgentRegistry) -> InteractionExecutor:
    return InteractionExecutor(bus=bus, registry=registry,
                               permissions=PermissionMatrix())


# ── protocol: 两层类型系统 ─────────────────────────────────

class TestProtocol:
    def test_standard_event_defaults(self):
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request,
                           payload={"content": "你好"})
        assert se.id  # uuid 自动生成
        assert se.priority == 3
        assert se.type == EventType.human_request

    def test_domain_to_protocol_mapping_cover_19_types(self):

        assert DOMAIN_TO_PROTOCOL["TASK_CREATED"] == "agent_delegate"
        assert DOMAIN_TO_PROTOCOL["TASK_PHASE_COMPLETE"] == "agent_report"
        assert DOMAIN_TO_PROTOCOL["TRAIN_COMPLETE"] == "system_event"
        assert DOMAIN_TO_PROTOCOL["TASK_CONFIRMED"] == "approval"
        assert len(DOMAIN_TO_PROTOCOL) >= 19

    def test_to_bus_event_domain_carrying(self):
        se = StandardEvent(
            source="main", target="coding", type=EventType.agent_delegate, priority=2,
            payload={"event_type": "TASK_CREATED", "task_id": "t-1", "title": "改代码"})
        evt = to_bus_event(se)
        # 域事件类型 → evt.type (消费者兼容); 协议类型 → protocol_type
        assert evt.type == "TASK_CREATED"
        assert evt.protocol_type == "agent_delegate"
        assert evt.payload == {"task_id": "t-1", "title": "改代码"}
        assert evt.reply_to is None

    def test_to_bus_event_human_request_no_domain(self):
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request, priority=3,
                           payload={"content": "你好"})
        evt = to_bus_event(se)
        # 无域事件 → type = 协议类型本身
        assert evt.type == "human_request"
        assert evt.protocol_type is None
        assert evt.payload == {"content": "你好"}

    def test_to_bus_event_capability_default_from_registry(self, bus):
        """B9: 域事件 capability 默认值从注册表补 — COLLAB_STARTED → planning。

        发布方 (executor._collab_request_approval) 不显式传 capability,
        publish_standard 转 to_bus_event 时从 29 注册表补 → 定向路由给 planner,
        不再退化为广播给所有 agent。
        """
        se = StandardEvent(
            source="main", target=None, type=EventType.approval, priority=4,
            payload={"event_type": "COLLAB_STARTED",
                     "collab_id": "c_a001", "goal": "调研", "project": "DemoLab"})
        evt = to_bus_event(se)
        assert evt.type == "COLLAB_STARTED"
        assert evt.capability == "planning"  # ← 29 注册表默认值
        # capability=planning → 只有声明 planning 的消费者 (planner pipeline) 可见
        bus.publish(evt)
        assert len(bus.consume("planner", capabilities={"planning"})) == 1
        assert bus.consume("scheduler", capabilities=set()) == []

    def test_from_bus_event_roundtrip(self, bus: SQLiteEventBus):
        se = StandardEvent(
            source="coding", target="main", type=EventType.agent_report, priority=2,
            payload={"event_type": "TASK_PHASE_COMPLETE", "task_id": "t-1",
                     "agent": "coding", "phase": "task", "summary": "完成"})
        evt = to_bus_event(se)
        evt = bus.publish(evt)
        se2 = from_bus_event(evt)
        assert se2.type == EventType.agent_report
        assert se2.payload["event_type"] == "TASK_PHASE_COMPLETE"
        assert se2.target == "main"
        assert se2.id == evt.id

    def test_from_bus_event_corrupt_protocol_falls_back(self, bus):
        """R12: poison protocol_type → system_event + _corrupt, 不抛 ValueError (防 drain 死循环)。"""
        from src.events.types import Event
        bad = Event(type="TASK_PHASE_COMPLETE", source="coding_1", target="main",
                    protocol_type="not-a-real-protocol",
                    payload={"task_id": "t1", "agent": "c", "phase": "p", "summary": "s"})
        se = from_bus_event(bad)  # 曾 EventType("not-a-real-protocol") 抛 ValueError → 卡游标
        assert se.type == EventType.system_event
        assert se.payload.get("_corrupt") is True
        assert se.payload["event_type"] == "TASK_PHASE_COMPLETE"


# ── executor: 协作工具 + 权限 ───────────────────────────────

class TestExecutorCollab:
    def test_delegate_task_publishes_targeted_agent_delegate(self, executor, registry):
        """ 2026-08-13 契约更新 (DemoArm 实测修复): delegate_task 不再发布
        TASK_CREATED 域事件 — 曾广播 (target=None) 被 Scheduler 截胡误判成
        "目标 agent 想 spawn 默认模板" → TASK_ESCALATED + ack-failed → 任务静默死亡。
        现改发协议类型 agent_delegate + target=目标 agent 定向 → 仅目标 worker
        GroupBus (ev_types 含 agent_delegate) 可达, Scheduler 过滤器不匹配不消费。
        """
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        main = [a for a in registry.list_agents() if a.template_id == "main"][0]
        r = executor.execute(
            {"id": "call-1", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "重构抓取模块",
                           "manager_id": main.id}},
            main)
        assert r.success, r.error
        assert r.output["event_id"]
        evts = executor.bus.list_events()
        delegates = [e for e in evts if e.type == "agent_delegate"]
        assert len(delegates) == 1, f"期望 1 条 agent_delegate, 实得 {[e.type for e in evts]}"
        d = delegates[0]
        # 定向路由信封: source=派发者, target=目标 agent (不再是 TASK_CREATED 广播)
        assert d.source == main.id
        assert d.target == coding.id
        assert d.payload["agent_id"] == coding.id
        assert d.payload["content"] == "重构抓取模块"
        # Scheduler 不再可见任何 TASK_CREATED (防截胡)
        assert not [e for e in evts if e.type == "TASK_CREATED"]
        # 协议层派生: agent_delegate (from_bus_event 不重建 event_type)
        assert from_bus_event(d).type == EventType.agent_delegate
        assert "event_type" not in (d.payload or {})

    def test_delegate_task_worker_cannot_delegate(self, executor, registry):

        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        research = registry.spawn_worker("research", "调研", manager_id="main")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": research.id, "requirement": "调研"}},
            coding)
        assert not r.success
        assert "无权使用协作工具" in r.error

    def test_report_result_targets_direct_manager(self, executor, registry, tmp_path):
        # coding 汇报 → 定向 main (直接 manager), 落收件箱
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        r = executor.execute(
            {"id": "c", "name": "report_result",
             "arguments": {"agent_id": coding.id, "result_summary": "重构完成",
                           "success": True}},
            coding)
        assert r.success, r.error
        assert r.output["target"] == "main"
        evts = executor.bus.peek("main", limit=10)
        complete = [e for e in evts if e.type == "TASK_PHASE_COMPLETE"]
        assert complete
        assert complete[0].target == "main"
        # CM-2: 收件箱落盘
        from src.agent.inbox import read_inbox
        assert read_inbox("main")
        # 协议层: agent_report — DB 持久化 protocol_type 是 N2 的工作;
        #   此处验证 from_bus_event 派生路径 (旧事件无 protocol_type → 按域类型推导)
        se2 = from_bus_event(complete[0])
        assert se2.type == EventType.agent_report
        assert se2.payload["event_type"] == "TASK_PHASE_COMPLETE"

    def test_report_result_impersonation_rejected(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        other = registry.register_core("planner", "规划", manager_id="main")
        r = executor.execute(
            {"id": "c", "name": "report_result",
             "arguments": {"agent_id": coding.id, "result_summary": "x"}},
            other)  # planner 假装 coding 汇报 → 拒绝
        assert not r.success

    def test_request_manager_escalates_to_manager(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        r = executor.execute(
            {"id": "c", "name": "request_manager",
             "arguments": {"agent_id": coding.id, "requirement": "缺训练权限"}},
            coding)
        assert r.success, r.error
        evts = executor.bus.peek("main", limit=10)
        failed = [e for e in evts if e.type == "AGENT_FAILED"]
        assert failed
        assert failed[0].target == "main"
        assert "上报" in failed[0].payload["failure_summary"]

    def test_request_approval_main_only(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        # worker 用 → 拒绝
        r = executor.execute({"id": "c", "name": "request_approval",
                              "arguments": {"goal": "大任务"}}, coding)
        assert not r.success
        # main 用 → COLLAB_STARTED
        main = [a for a in registry.list_agents() if a.template_id == "main"][0]
        r2 = executor.execute({"id": "c2", "name": "request_approval",
                               "arguments": {"goal": "优化机械臂"}}, main)
        assert r2.success, r2.error
        assert r2.output["collab_id"]


# ── executor: 本地工具 + 权限硬约束 ─────────────────────────

class TestExecutorTools:
    def test_can_direct_use_enforced(self, executor, registry):
        # coding 可以直接用 shell (permissions.yaml direct_use)
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        assert executor.permissions.can_direct_use("coding", "shell")
        # main 不能直接用 shell (硬约束: 只读 + commit + 协调)
        assert not executor.permissions.can_direct_use("main", "shell")

    def test_regular_tool_execution(self, executor, registry):
        # 用假 tool_registry 避免真实 shell 副作用
        class FakeTools:
            @classmethod
            def get(cls, name):
                return None
            @classmethod
            def execute(cls, name, **kwargs):
                from src.tools.tool_spec import ToolResult
                return ToolResult.ok({"echo": kwargs.get("command", "")})
        ex = InteractionExecutor(bus=executor.bus, registry=executor.registry,
                                 permissions=executor.permissions,
                                 tool_registry=FakeTools)
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        r = ex.execute({"id": "c", "name": "shell", "arguments": {"command": "echo hi"}},
                       coding)
        assert r.success
        assert r.output["echo"] == "echo hi"

    def test_unknown_tool_returns_error_not_raise(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        r = executor.execute({"id": "c", "name": "not_a_tool", "arguments": {}}, coding)
        assert r.success is False  # 结构化 error, 不抛异常


# ── loop: API Tool-Call Loop 驱动 ───────────────────────────

class FakeEngine:
    """mock api_engine: 第一轮回 tool_calls, 第二轮回最终文本。"""

    def __init__(self, tool_calls, final_text):
        self.tool_calls = tool_calls
        self.final_text = final_text
        self.round = 0

    def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
        self.round += 1
        if self.round == 1:
            return ModelResponse(content="", tool_calls=self.tool_calls)
        return ModelResponse(content=self.final_text)


class TestLoop:
    def test_loop_tool_call_then_final(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        fake = FakeEngine(
            tool_calls=[{"id": "call-1", "name": "report_result",
                         "arguments": {"agent_id": coding.id, "result_summary": "完成"}}],
            final_text="搞定")
        loop = InteractionLoop(executor=executor, api_engine=fake, max_rounds=5)
        messages = [ModelMessage(role="user", content="干活")]
        result = loop.run(messages, coding)
        assert result.final_text == "搞定"
        assert result.rounds == 2
        assert len(result.tool_calls) == 1
        # tool 结果消息已回传 (消息历史保留)
        assert any(m.role == "tool" for m in messages)

    def test_loop_stop_signal_interrupts(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        fake = FakeEngine([], "text")
        stop = threading.Event()
        stop.set()  # 已置位 → 首轮即中断
        loop = InteractionLoop(executor=executor, api_engine=fake, max_rounds=5,
                               stop_signal=stop)
        result = loop.run([ModelMessage(role="user", content="hi")], coding)
        assert result.interrupted

    def test_loop_max_rounds_guard(self, executor, registry):
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]

        class InfiniteEngine:
            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                return ModelResponse(
                    content="", tool_calls=[{"id": "c", "name": "request_manager",
                                             "arguments": {"agent_id": coding.id,
                                                           "requirement": "x"}}])

        loop = InteractionLoop(executor=executor, api_engine=InfiniteEngine(),
                               max_rounds=3)
        result = loop.run([ModelMessage(role="user", content="hi")], coding)
        assert result.error  # 超 max_rounds 且收尾轮也无输出 → 报错 (防无限循环)

    def test_loop_max_rounds_wrapup_returns_summary(self, executor, registry):
        """ 2026-08-14 (DemoArm 实测 main/coding 双双被 max_rounds=20 截停,
        消息标 failed "agent 不工作"): 达到 max_rounds 后收尾轮 (不带工具) 成功 →
        正常返回 final_text, 消息不再 failed。"""
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]

        class WrapUpEngine:
            def __init__(self):
                self.round = 0

            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                self.round += 1
                if tools:
                    return ModelResponse(
                        content="", tool_calls=[{"id": "c", "name": "request_manager",
                                                 "arguments": {"agent_id": coding.id,
                                                               "requirement": "x"}}])
                return ModelResponse(content="已执行 3 轮, 任务进行中, 稍后汇报")

        loop = InteractionLoop(executor=executor, api_engine=WrapUpEngine(),
                               max_rounds=3)
        result = loop.run([ModelMessage(role="user", content="hi")], coding,
                          tools=[{"type": "function", "function": {"name": "request_manager"}}])
        assert not result.error
        assert "已执行 3 轮" in (result.final_text or "")
        assert result.rounds == 4  # 3 工具轮 + 1 收尾轮


class TestParallelToolExecution:
    """P2 (2026-08-14, harness tool-calls.ts 移植): parallel_ok 工具并行 + model order 提交。"""

    class SlowTools:
        """慢工具: get 返回 None → _is_parallel_ok True → 走并行; 记录最大并发。"""
        _lock = threading.Lock()
        _current = 0
        _max_concurrent = 0
        _completed: list[str] = []

        @classmethod
        def reset(cls):
            cls._current = 0
            cls._max_concurrent = 0
            cls._completed = []

        @classmethod
        def get(cls, name):
            return None

        @classmethod
        def execute(cls, name, **kwargs):
            from src.tools.tool_spec import ToolResult
            idx = str(kwargs.get("idx", "?"))
            with cls._lock:
                cls._current += 1
                cls._max_concurrent = max(cls._max_concurrent, cls._current)
            # 完成顺序与 idx 相反 (验证结果按 model order 提交, 而非完成顺序)
            time.sleep(0.35 - 0.1 * int(idx))
            with cls._lock:
                cls._current -= 1
                cls._completed.append(idx)
            return ToolResult.ok({"idx": idx, "done": True})

    def _make_loop_with_slow_tools(self, executor, registry, tool_calls, n=4):
        from src.interaction.executor import InteractionExecutor
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        ex = InteractionExecutor(bus=executor.bus, registry=executor.registry,
                                 permissions=executor.permissions,
                                 tool_registry=self.SlowTools)
        fake = FakeEngine(tool_calls=tool_calls, final_text="完成")
        loop = InteractionLoop(executor=ex, api_engine=fake, max_rounds=n)
        return loop, coding

    def test_parallel_tools_execute_concurrently(self, executor, registry):
        """3 个 parallel_ok 工具 → 并发执行 (最大并发 > 1)。"""
        self.SlowTools.reset()
        tool_calls = [{"id": f"c{i}", "name": "shell",
                       "arguments": {"idx": str(i), "command": "echo x"}} for i in range(3)]
        loop, coding = self._make_loop_with_slow_tools(executor, registry, tool_calls)
        messages = [ModelMessage(role="user", content="干活")]
        result = loop.run(messages, coding)
        assert result.final_text == "完成"
        assert self.SlowTools._max_concurrent > 1, "并行未生效"
        assert self.SlowTools._max_concurrent <= 4, "超出 bounded pool 上限"

    def test_results_committed_in_model_order(self, executor, registry):
        """并行执行但结果按 model order (调用顺序) 提交 — 消息顺序稳定。"""
        self.SlowTools.reset()
        tool_calls = [{"id": f"c{i}", "name": "shell",
                       "arguments": {"idx": str(i), "command": "echo x"}} for i in range(3)]
        loop, coding = self._make_loop_with_slow_tools(executor, registry, tool_calls)
        messages = [ModelMessage(role="user", content="干活")]
        loop.run(messages, coding)
        # 完成顺序 2,1,0 (sleep 反序) — 但 tool 消息必须按 0,1,2 提交
        assert self.SlowTools._completed == ["2", "1", "0"], "工具完成顺序应为反序 (测试前提)"
        tool_msgs = [m for m in messages if m.role == "tool"]
        assert len(tool_msgs) == 3
        for i, m in enumerate(tool_msgs):
            assert f'"idx": "{i}"' in m.content, f"第 {i} 条 tool 消息内容顺序错"

    def test_collab_tools_serial_and_results_paired(self, executor, registry):
        """协作工具 (report_result) 串行执行 + tool_calls/tool 结果配对完整。"""
        coding = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        fake = FakeEngine(
            tool_calls=[
                {"id": "call-1", "name": "report_result",
                 "arguments": {"agent_id": coding.id, "result_summary": "并行测试"}},
                {"id": "call-2", "name": "report_result",
                 "arguments": {"agent_id": coding.id, "result_summary": "第二条"}}],
            final_text="搞定")
        loop = InteractionLoop(executor=executor, api_engine=fake, max_rounds=3)
        messages = [ModelMessage(role="user", content="hi")]
        result = loop.run(messages, coding)
        assert result.final_text == "搞定"
        assert len(result.tool_calls) == 2
        tool_msgs = [m for m in messages if m.role == "tool"]
        assert len(tool_msgs) == 2  # 配对完整 (DeepSeek 要求 tool_calls 后跟结果)
