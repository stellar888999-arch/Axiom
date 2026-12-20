"""
N4 Agent 主循环 + N5 API Tool-Call Loop 引擎测试。

N5 (src/agent/api_loop.py):
  - resolve_model: model_hint → 模型 id
  - ApiLoopEngine.complete: 调 DeepSeekService + 43 压缩检测 (usage/limit ≥ 0.8)

N4 (src/agent/loop.py):
  - run_once: drain Group Bus → build context → API loop → reply human → ack → checkpoint
  - _build_tools: direct_use 白名单 + 协作工具角色矩阵过滤
  - _format_inputs: 按协议类型格式化
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.api_loop import ApiLoopEngine, resolve_model
from src.agent.loop import AgentLoop
from src.events.sqlite_bus import SQLiteEventBus
from src.events.group_bus import GroupBus
from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.agent.permissions import PermissionMatrix
from src.interaction.executor import InteractionExecutor
from src.interaction.frontend import EventStreamHub
from src.interaction.loop import InteractionLoop
from src.interaction.protocol import EventType, StandardEvent
from src.model_adapter.base import ModelMessage, ModelResponse


# ── N5: API 引擎 ──────────────────────────────────────────

class FakeService:
    """mock DeepSeekService.complete — 记录调用, 返回固定响应。"""

    def __init__(self, text="", tool_calls=None, usage=None):
        self.text = text
        self.tool_calls = tool_calls
        self.usage = usage or {}
        self.calls = 0

    def complete(self, messages, tools=None, model=None, on_chunk=None, on_reasoning=None):
        self.calls += 1
        return ModelResponse(content=self.text, tool_calls=self.tool_calls,
                             usage=self.usage)


class TestApiLoopEngine:
    def test_resolve_model(self):
        assert resolve_model("pro") == "gpt-6.1-sol"
        assert resolve_model("flash") == "deepseek-flash"
        assert resolve_model("reasoner") == "deepseek-v4-reasoner"
        assert resolve_model(None) is None
        assert resolve_model("pro", model="custom") == "custom"

    def test_complete_calls_service(self):
        svc = FakeService(text="你好")
        eng = ApiLoopEngine(service=svc)
        resp = eng.complete([ModelMessage(role="user", content="hi")])
        assert resp.content == "你好"
        assert svc.calls == 1

    def test_compression_detection(self):
        svc = FakeService(usage={"prompt_tokens": 900_000})  # 90% of 1M
        eng = ApiLoopEngine(service=svc, context_limit=1_000_000)
        eng.complete([ModelMessage(role="user", content="x")])
        assert eng.compression_due is True
        assert eng.last_usage["prompt_tokens"] == 900_000

    def test_no_compression_below_threshold(self):
        svc = FakeService(usage={"prompt_tokens": 100_000})
        eng = ApiLoopEngine(service=svc, context_limit=1_000_000)
        eng.complete([ModelMessage(role="user", content="x")])
        assert eng.compression_due is False


# ── N4: Agent 主循环 ──────────────────────────────────────

class FakeEngine:
    """返回固定最终文本 (无工具调用) — 单轮完成。"""

    def __init__(self, text="完成"):
        self.text = text

    def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
        return ModelResponse(content=self.text)


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    main = reg.register_core("main", "主协调", manager_id="main")
    reg.transition(main.id, AgentStatus.READY)
    return reg


def _main_agent(registry):
    return [a for a in registry.list_agents() if a.template_id == "main"][0]


def _make_loop(bus, registry, frontend, text="回复内容", event_types=None):
    """接线 main AgentLoop: Group Bus + InteractionLoop + FakeEngine。

    session_dir: 独立临时目录 (持久 Session 测试隔离, 不写真实 state/sessions)。
    event_types: GroupBus 消费类型过滤 (默认 None = 全部; 内部事件测试需显式传)。
    """
    import tempfile
    main = _main_agent(registry)
    gb = GroupBus(bus, "main", "main", event_types=event_types)
    ex = InteractionExecutor(bus=bus, registry=registry,
                             permissions=PermissionMatrix())
    iloop = InteractionLoop(executor=ex, api_engine=FakeEngine(text))
    loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                     registry=registry, system_bus=bus, frontend=frontend,
                     session_dir=tempfile.mkdtemp(prefix="dsh_sess_"))
    return loop, gb


class TestAgentLoop:
    def test_run_once_consumes_human_request_and_replies(self, bus, registry):
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        loop, gb = _make_loop(bus, registry, frontend, text="已收到, 正在分析")
        # 发一条人消息
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "优化抓取策略"}))
        handled = loop.run_once()
        assert handled == 1
        # 回复到前端
        assert len(received) == 1
        se = received[0]
        assert se.type == EventType.agent_report
        assert "已收到" in se.payload["content"]

        #   任务结束自动汇报 MEMORY_SUMMARY 是合法产物 (system_bus=bus → 广播进同 bus)。
        leftover = gb.drain()
        assert not any(e.type == EventType.human_request for e in leftover), \
            f"human_request 被重投: {leftover}"

    def test_internal_event_does_not_reply(self, bus, registry):
        """ 2026-08-14 重复回复根治 (Axiom工作流实测: 每条 human_request

        回 2 次 — memory-manager 的 TASK_PHASE_COMPLETE 触发 main 重复回复):
        纯内部感知事件 (TASK_PHASE_COMPLETE/AGENT_FAILED/TASK_ESCALATED) 处理
        结果**不回复用户** (静默进 Session), 只有任务触发/MEMORY_SUMMARY 才回复。
        """
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        loop, gb = _make_loop(bus, registry, frontend, text="内部事件响应",
                              event_types={"human_request", "TASK_PHASE_COMPLETE",
                                           "MEMORY_SUMMARY"})
        # 发一条 TASK_PHASE_COMPLETE (memory-manager → main 的完成通知)
        bus.publish_standard(StandardEvent(
            source="memory-manager@Axiom", target="main",
            type=EventType.system_event, priority=3,
            payload={"event_type": "TASK_PHASE_COMPLETE",
                     "task_id": "t1", "agent": "memory-manager@Axiom",
                     "phase": "done", "summary": "处理完成"}))
        handled = loop.run_once()
        assert handled == 1
        # 不回复用户
        assert len(received) == 0, f"内部事件不得回复用户: {received}"
        # 但结果进了 Session (main 下次任务能看到"memory-manager 完成了")
        assert loop._session.messages, "内部事件处理结果应进 Session"
        assert any("TASK_PHASE_COMPLETE" in str(m.get("content") or "")
                   or "处理完成" in str(m.get("content") or "")
                   for m in loop._session.messages)

    def test_memory_summary_still_replies(self, bus, registry):
        """ 2026-08-14: MEMORY_SUMMARY 收条仍是设计行为 (memory_manager 简短确认),
        修复不得误伤。"""
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        loop, gb = _make_loop(bus, registry, frontend, text="已收到记忆汇报",
                              event_types={"human_request", "TASK_PHASE_COMPLETE",
                                           "MEMORY_SUMMARY"})
        bus.publish_standard(StandardEvent(
            source="coding:g", target="main", type=EventType.system_event, priority=3,
            payload={"event_type": "MEMORY_SUMMARY", "summary": "经验", "trigger": "auto"}))
        handled = loop.run_once()
        assert handled == 1
        assert len(received) == 1, "MEMORY_SUMMARY 应回复收条"

    def test_memory_ack_consumed_silently_without_llm(self, bus, registry):
        """②b (2026-08-15 用户原则「谁发的 memory 谁收完成信息」): MEMORY_SUMMARY_ACK
        定向送达 sender 后**静默收下** — 不调 LLM、不回复、事件被 ack。

        曾: 过滤器不含该类型 → ACK 永久 pending 堆积 (661 条);
        若直接喂 LLM → 每条 ACK 一次 API 调用 (洪泛)。纯 ACK 输入 → 直接 ack 返回。
        """
        class BoomEngine(FakeEngine):
            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                raise AssertionError("ACK-only 输入不得调用 LLM")

        import tempfile
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main",
                      event_types={"human_request", "MEMORY_SUMMARY_ACK"})
        ex = InteractionExecutor(bus=bus, registry=registry,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=BoomEngine())
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=frontend,
                         session_dir=tempfile.mkdtemp(prefix="dsh_sess_"))
        bus.publish_standard(StandardEvent(
            source="memory_manager", target="main", type=EventType.system_event,
            priority=1,
            payload={"event_type": "MEMORY_SUMMARY_ACK", "orig_event_id": "evt_1",
                     "entry_id": "mem_evt_1", "final_importance": 0.8,
                     "level": 1, "conflict": False}))
        handled = loop.run_once()
        assert handled == 1
        assert len(received) == 0, "ACK 不得回复用户"
        # 事件已被 ack → 不再 pending (重投为空)
        leftover = gb.drain()
        assert not any("MEMORY_SUMMARY_ACK" in str(getattr(e.type, "value", e.type))
                       for e in leftover)
        # 纯收条不进 Session (不污染上下文)
        assert not loop._session.messages

    def test_multiple_rapid_messages_each_get_reply(self, bus, registry):
        """ 2026-08-13 后端吞消息修复: 3 条快速 human_request → 每条独立回复。

        曾把攒下的一批任务输入合成一次 API 调用 → 发 N 条只回 1 条 (实测 3→1)。
        修复: run_once 只处理一个任务触发, 多余不 ack (bus 游标不推进, 下轮重取)。
        """
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        loop, gb = _make_loop(bus, registry, frontend, text="收到")
        for i in range(3):
            bus.publish_standard(StandardEvent(
                source="human", target="main", type=EventType.human_request, priority=3,
                payload={"content": f"消息 {i}"}))
        # 逐轮处理直到 3 条都回复 (最多 6 轮)
        for _ in range(6):
            loop.run_once()
            if len(received) >= 3:
                break
        assert len(received) == 3, f"3 条消息应 3 条回复, 实际 {len(received)}"
        # 全部 ack, 无 human_request 残留
        leftover = gb.drain()
        assert not any(e.type == EventType.human_request for e in leftover), \
            f"有人消息残留未处理: {leftover}"

    def test_run_once_empty_idle(self, bus, registry):
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        assert loop.run_once() == 0  # 无输入 → 空轮

    def test_set_status_running_uses_enum(self, bus, registry):
        """R5: 状态迁移用 AgentStatus 枚举 — 曾传字符串 → ValueError 被吞 → 永不变 RUNNING。"""
        from src.agent.models import AgentStatus
        main = _main_agent(registry)
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        loop._set_status_running()
        assert registry.get(main.id).status == AgentStatus.RUNNING
        loop._set_status_ready()
        assert registry.get(main.id).status == AgentStatus.READY

    def test_save_checkpoint_writes_real_state(self, bus, registry, tmp_path):
        """R11: checkpoint 落真实状态 (曾永远空桩 — task_state/key_conclusions 恒空)。"""
        import json
        from pathlib import Path
        from src.interaction.loop import LoopResult
        main = _main_agent(registry)
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        # 用真实结果落 checkpoint
        loop._save_checkpoint(LoopResult(
            final_text="- 结论一\n- 结论二\n完成调研",
            rounds=3,
            tool_calls=[{"id": "c1"}],
        ))
        ck = registry.load_checkpoint(main.id)
        assert ck is not None
        assert ck["task_state"]["rounds"] == 3
        assert ck["task_state"]["tool_calls"] == 1
        assert ck["key_conclusions"] == ["- 结论一", "- 结论二"]
        assert ck["status"] == "ready"

    def test_run_once_saves_checkpoint(self, bus, registry, tmp_path):
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "任务"}))
        loop.run_once()
        main = _main_agent(registry)
        ckpt = registry.load_checkpoint(main.id)
        assert ckpt is not None
        assert ckpt["agent_id"] == main.id

    def test_build_tools_permission_filtered(self, bus, registry):
        main = _main_agent(registry)
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        tools = loop._build_tools()
        names = {t["name"] for t in tools}
        # main direct_use: 只读 + commit 工具 (无 shell/python)
        assert "shell" not in names
        assert "file_read" in names

        assert "delegate_task" in names
        assert "request_approval" in names

    def test_format_inputs_human_request(self, bus, registry):
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request, priority=3,
                           payload={"content": "帮我查资料"})
        text = loop._format_inputs([se])
        assert "用户消息" in text
        assert "帮我查资料" in text

    def test_project_snapshot_uses_current_input_project(self, bus, registry):
        """ 2026-08-14 P0-2 联动修复 (冒烟实测抓出): [项目] 快照必须反映**本轮**

        输入的 project — 曾 _format_inputs 在 [项目] 快照之后执行 → 首轮快照用上轮
        残留/空值 → LLM 看不到自己项目, 从 Agent 目录猜 → 幻觉 "我是 main_1 / ExampleProject"
        (main_7 收到 DemoArm 消息)。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        loop._current_project = "D:\\旧残留项目"  # 模拟上轮残留
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request, priority=3,
                           payload={"content": "P0-2 验证"},
                           project="D:\\C盘\\Users\\demo\\Desktop\\DemoArm")
        messages = loop._build_context([se])
        proj_msgs = [m.content for m in messages
                     if m.role == "user" and m.content.startswith("[项目]")]
        assert len(proj_msgs) == 1
        assert "DemoArm" in proj_msgs[0]
        assert "旧残留项目" not in proj_msgs[0], "快照不得用上轮残留项目"
        assert loop._current_project == "D:\\C盘\\Users\\demo\\Desktop\\DemoArm"

    def test_session_includes_previous_conversation_and_tools(self, bus, registry):
        """ 2026-08-14 持久 Session (54): 上下文 = 前缀 + session 原样 —

        历史对话与工具往返原样保留 (字节不变 → 前缀缓存结构性命中), 不再二手转述。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        # 预置 session: 之前任务的对话 + 工具往返 (原样 dict)
        loop._session.reset([
            {"role": "user", "content": "[用户消息] 记住: 代号 ZETA-9"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "name": "file_read", "arguments": {"path": "README.md"}}]},
            {"role": "tool", "content": "README 全文: xxx", "tool_call_id": "c1"},
            {"role": "assistant", "content": "已记住 ZETA-9"},
        ])
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request, priority=3,
                           payload={"content": "代号是什么?"}, project="PROJ_X")
        messages = loop._build_context([se])
        contents = [m.content for m in messages]
        # session 原样展开 (工具往返完整保留)
        assert any("记住: 代号 ZETA-9" in c for c in contents)
        assert any("README 全文: xxx" in c for c in contents)
        assert any("已记住 ZETA-9" in c for c in contents)
        # 输入 append 且不重复
        assert contents.count("[用户消息] 代号是什么?") == 1
        # 本轮输入也进了 session (内存, 成功才保存)
        assert loop._session.messages[-1]["content"] == "[用户消息] 代号是什么?"

    def test_session_commit_extracts_session_part(self, bus, registry):
        """ 54: _session_commit 从完整 messages (前缀+session+新增) 提取会话部分

        — system/目录/项目 前缀剔除, 历史+输入+工具往返+回复全保留。"""
        from src.model_adapter.base import ModelMessage
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        messages = [
            ModelMessage(role="system", content="角色 prompt"),
            ModelMessage(role="system", content="[模型] deepseek-v4-pro (实例锁定)"),
            ModelMessage(role="user", content="[Agent 目录] ..."),
            ModelMessage(role="user", content="[项目] PROJ_X (...)"),
            ModelMessage(role="user", content="[用户消息] 旧输入"),
            ModelMessage(role="assistant", content="旧回复"),
            ModelMessage(role="user", content="[用户消息] 本轮输入"),
            ModelMessage(role="assistant", content="",
                         tool_calls=[{"id": "c1", "name": "file_read",
                                      "arguments": {}}]),
            ModelMessage(role="tool", content="结果", tool_call_id="c1"),
            ModelMessage(role="assistant", content="最终回复"),
        ]
        loop._session_commit(messages)
        assert loop._session.messages[0]["content"] == "[用户消息] 旧输入"
        assert loop._session.messages[-1]["content"] == "最终回复"
        assert len(loop._session.messages) == 6  # 4 前缀剔除, 6 会话保留
        # 落盘 (原子快照) + 可重新加载
        import os
        assert os.path.exists(loop._session.path)
        loop2, _ = _make_loop(bus, registry, EventStreamHub())
        loop2._session.path = loop._session.path
        loop2._session.messages = loop2._session._load()
        assert loop2._session.messages[-1]["content"] == "最终回复"

    def test_session_rollback_on_interrupt(self, bus, registry):
        """ 54: 中断/失败 → session 回滚到任务前 (输入不残留, 下轮重投不重复)。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        loop._session.reset([{"role": "user", "content": "[用户消息] 旧输入"}])
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request, priority=3,
                           payload={"content": "新输入"}, project="PROJ_X")
        loop._session_pre_len = len(loop._session.messages)
        loop._build_context([se])  # 输入已 append
        assert len(loop._session.messages) == 2
        loop._session_rollback()
        assert len(loop._session.messages) == 1, "回滚后输入不得残留"
        assert loop._session.messages[0]["content"] == "[用户消息] 旧输入"

    def test_session_persists_across_agent_restart(self, bus, registry):
        """ 54: session 跨进程/重启连续 (文件加载)。"""
        import tempfile
        sdir = tempfile.mkdtemp(prefix="dsh_sess2_")
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main")
        ex = InteractionExecutor(bus=bus, registry=registry,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=FakeEngine("回复"))
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=None,
                         session_dir=sdir)
        loop._session.reset([{"role": "user", "content": "[用户消息] 记住 X"}])
        loop._session.save()
        # 新实例 (模拟重启) 加载同一 session
        loop2 = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                          registry=registry, system_bus=bus, frontend=None,
                          session_dir=sdir)
        assert loop2._session.messages[0]["content"] == "[用户消息] 记住 X"

    def test_format_inputs_system_event_carries_source_and_project(self, bus, registry):
        """ 2026-08-14 跨项目幻觉引用根治 (DemoArm 实测: memory-manager_7 收条
        写"收到 main_4 汇报"实为 main_7): 系统事件 (MEMORY_SUMMARY 等) 曾无来源标注
        → LLM 看不到来源只能从 Agent 目录猜 → 幻觉引用错误 agent。且系统事件不设
        _current_project → 收条回复 proj='' → 项目视图过滤后不可见。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        loop._current_project = ""  # 模拟全新实例
        se = StandardEvent(source="main_7", target=None,
                           type=EventType.system_event, priority=3,
                           payload={"event_type": "MEMORY_SUMMARY",
                                    "summary": "从臂校准指引", "trigger": "auto"},
                           project="D:\\C盘\\Users\\demo\\Desktop\\DemoArm")
        text = loop._format_inputs([se])
        assert "系统事件 from main_7" in text, f"来源缺失: {text!r}"
        assert "MEMORY_SUMMARY" in text
        # 项目继承: 系统事件也更新 _current_project (回复不再 proj='')
        assert loop._current_project == "D:\\C盘\\Users\\demo\\Desktop\\DemoArm"

    def test_format_inputs_delegate_carries_source(self, bus, registry):
        """委托事件同样带来源 (与汇报/系统事件对齐)。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        se = StandardEvent(source="main_7", target="coding_1",
                           type=EventType.agent_delegate, priority=3,
                           payload={"requirement": "写 hello.py"})
        text = loop._format_inputs([se])
        assert "任务派发 from main_7" in text

    def test_delegate_inherits_project(self, bus, registry):
        """ 2026-08-14 worker 干活不可见根治 (科研项目实测: main 委派 coding:g,

        coding 对话区看不到 — 曾 agent_delegate 分支不继承 project → worker
        干活事件 proj='' → 前端项目过滤后不可见)。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        loop._current_project = ""
        se = StandardEvent(source="main@Axiom", target="coding:g",
                           type=EventType.agent_delegate, priority=3,
                           payload={"requirement": "echo 测试"},
                           project=r"D:\C盘\Users\demo\Desktop\Axiom")
        text = loop._format_inputs([se])
        assert "任务派发 from main@Axiom" in text
        assert loop._current_project == r"D:\C盘\Users\demo\Desktop\Axiom", \
            "委派应继承项目 (worker 干活事件可见)"

    def test_run_loop_exits_on_stop_event(self, bus, registry):
        import threading
        frontend = EventStreamHub()
        stop = threading.Event()
        loop, gb = _make_loop(bus, registry, frontend)
        loop.stop_event = stop
        # 一有输入就处理, 然后 stop
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "一次"}))
        # P3 (2026-08-06): 曾无断言 (只靠"不 hang"隐性通过, 吞异常也绿) — 补真实断言。
        handled = loop.run_once()  # 处理一轮输入
        assert handled == 1
        stop.set()  # 置位 → run 下一轮应立即退出
        assert loop.run() == 0  # stop 已 set → 不进入主循环, 干净返回

    def test_abort_event_acked_no_infinite_loop(self, bus, registry):
        """F6 (2026-08-06 第四次核查): abort 事件必须被 ack — 曾 run_once 的 abort
        分支在 try/finally 外 return 不 ack → abort 事件永久 pending → 每轮 drain 重投
        → agent 卡死循环 (永不处理正常消息)。验证: run_once 后 abort 已被消费, 不死循环。"""
        frontend = EventStreamHub()
        loop, gb = _make_loop(bus, registry, frontend)
        bus.publish_standard(StandardEvent(
            source="system", target="main", type=EventType.system_event, priority=5,
            payload={"action": "abort"}))
        handled = loop.run_once()
        assert handled == 1  # 检测到 abort → 终止本轮
        # 关键: abort 已 ack → 下一轮不再重投 (不会死循环)
        assert len(gb.drain()) == 0

    def test_d7_streaming_delta_pushed_once(self, bus, registry):
        """D7 (方案 Z): 有 frontend → delta 逐 chunk 推送 + final 恰好一次 (无双推)。"""
        class StreamEngine:
            def __init__(self):
                self.on_chunk_called = False

            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                if on_chunk is not None:
                    self.on_chunk_called = True
                    for chunk in ["你", "好", "！"]:
                        on_chunk(chunk)
                return ModelResponse(content="最终回复")

        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        engine = StreamEngine()
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main")
        ex = InteractionExecutor(bus=bus, registry=registry, permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=engine)
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=frontend)
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "流式测试"}))
        assert loop.run_once() == 1
        assert engine.on_chunk_called is True, "流式 API 应被调用 (on_chunk 传入)"
        deltas = [s for s in received if s.type == EventType.agent_delta]
        finals = [s for s in received if s.type == EventType.agent_report]
        assert len(deltas) == 3, f"应推 3 个 delta, 实际 {len(deltas)}"
        assert "".join(d.payload.get("content", "") for d in deltas) == "你好！"
        assert len(finals) == 1, f"final 应恰好一次 (无双推), 实际 {len(finals)}"
        assert finals[0].payload["content"] == "最终回复"

    def test_d7_no_frontend_delta_goes_to_bus(self, bus, registry):
        """D7 (P2, 2026-08-06): 无 frontend → delta 落 System Bus (生产 daemon 流式可被 SSE 拾取)。"""
        class StreamEngine:
            def __init__(self):
                self.on_chunk_called = False

            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                if on_chunk is not None:
                    self.on_chunk_called = True
                    on_chunk("逐")  # simulate delta
                    on_chunk("块")
                return ModelResponse(content="兜底回复")

        engine = StreamEngine()
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main")
        ex = InteractionExecutor(bus=bus, registry=registry, permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=engine)
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=None)
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "无前端"}))
        assert loop.run_once() == 1
        # P2 D7: 无 frontend 时 delta 通过 _delta_cb 落 bus
        assert engine.on_chunk_called is True, "无 frontend 也应走流式 (delta 落 bus)"
        # N20 (2026-08-07): group_members 必须含实际的 agent 实例 ID (main:g),
        #   因为 delta source=main:g (不是 "main")。生产 _group_members 会解析
        #   template_id → 实例 ID，测试需手动对齐。
        evts = bus.list_events(group_members={"main", "main:g"})
        # final 落 bus
        reports = [e for e in evts if e.protocol_type == "agent_report"]
        assert len(reports) == 1, f"final 应落 bus 1 条, 实际 {len(reports)}"
        assert "兜底回复" in reports[0].payload.get("content", "")
        # delta 也落 bus (source=main_1, target=NULL → source IN group_members → 可见)
        deltas = [e for e in evts if getattr(e, "protocol_type", "") == "agent_delta"]
        assert len(deltas) >= 1, f"delta 应落 bus, 实际 {len(deltas)}"

    def test_tool_start_and_result_published_to_bus(self, bus, registry):
        """  (2026-08-08): 无 frontend → tool_start + tool_result 都落 System Bus。

        曾 tool_result 只 append 内部 tool_results 从不发事件 → 前端只有执行中卡,
        永远无完成卡。修复后 _tool_result_cb 发布 tool_result (success/output/elapsed_ms)。
        """
        from src.tools.tool_spec import ToolResult
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main")
        ex = InteractionExecutor(bus=bus, registry=registry, permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=FakeEngine(text=""))
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=None)
        tc = {"id": "call_1", "name": "file_tree", "arguments": {"path": "/"}}
        loop._tool_cb(tc)
        loop._tool_result_cb(tc, ToolResult.ok({"files": ["a.py"]}, latency_ms=123))
        evts = bus.list_events(group_members={"main", "main:g"})
        # to_bus_event 把 payload.event_type pop 到 evt.type (域事件类型);
        # SSE 层 _event_to_dict 会经 from_bus_event 重建 payload.event_type。
        starts = [e for e in evts if e.type == "tool_start"]
        results = [e for e in evts if e.type == "tool_result"]
        assert len(starts) == 1, f"tool_start 应落 bus 1 条, 实际 {len(starts)}"
        assert len(results) == 1, f"tool_result 应落 bus 1 条, 实际 {len(results)}"
        # protocol_type = system_event (bus 路径) — 前端靠 payload.event_type 匹配
        assert results[0].protocol_type == "system_event"
        assert results[0].payload["tool"] == "file_tree"
        assert results[0].payload["success"] is True
        assert results[0].payload["elapsed_ms"] == 123

        #   曾 tool_result pending → 子 agent 消费广播当新输入 → 无限循环耗 1000 万 token
        assert starts[0].status == "done", f"tool_start 应直接 done (display-only), 实际 {starts[0].status}"
        assert results[0].status == "done", f"tool_result 应直接 done (display-only), 实际 {results[0].status}"
        # 子 agent (非 source) 消费不到 tool 事件 — 广播不进入任何 agent 输入流
        gb2 = GroupBus(bus, "coding", "coding")
        drained = gb2.drain(limit=10)
        tool_evts = [e for e in drained if e.type in ("tool_start", "tool_result")]
        assert len(tool_evts) == 0, f"子 agent 不应消费到 tool 事件, 实际 {len(tool_evts)}"
        assert "a.py" in str(results[0].payload["output"])




class TestAgentDirectory:
    def test_build_context_includes_agent_directory(self, bus, registry):
        """AD-1: 上下文含 [Agent 目录] 节 (user 快照消息), LLM 知道有哪些 agent。


        不随 agent 增删变化 (保 DeepSeek 前缀缓存)。
        """
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        # 加一个 worker, 目录应含它
        w = registry.spawn_worker("coding", "代码手", manager_id="main")
        dir_text = loop._build_agent_directory()
        assert dir_text  # 目录非空
        messages = loop._build_context([])
        # P0-1: 目录快照是 user 消息 (尾部快照), 不再是 system —
        #   注意: 角色 prompt 文本里也有「[Agent 目录]」字样 (说明节),
        #   必须用完整目录文本判断, 不能用字样。
        assert any(m.role == "user" and dir_text in m.content for m in messages)
        assert not any(m.role == "system" and dir_text in m.content for m in messages)
        agent_dir = next(m.content for m in messages if "(39 d 存在性快照" in m.content)
        # 目录列出 spawn 的 coding worker (存在性快照)
        assert w.id in agent_dir
        assert "coding" in agent_dir
        # AD-2: 强制实时查 (agent_tree 提示)
        assert "agent_tree" in agent_dir

    def test_system_prefix_stable_under_directory_change(self, bus, registry):
        """ P0-1 (2026-08-14): system 段只含静态角色 prompt + [模型] —

        agent 增删只改变 user 段目录快照, **system 消息字节不变** (前缀缓存不被击穿)。
        """
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        sys_before = [m.content for m in loop._build_context([]) if m.role == "system"]
        # 增删 agent → 目录变化
        w = registry.spawn_worker("coding", "代码手", manager_id="main")
        sys_after = [m.content for m in loop._build_context([]) if m.role == "system"]
        assert sys_before == sys_after, "system 前缀不得随目录变化"
        registry.transition(w.id, AgentStatus.TERMINATED)
        sys_after_term = [m.content for m in loop._build_context([]) if m.role == "system"]
        assert sys_before == sys_after_term, "system 前缀不得随 agent 终止变化"
        # system 段构成: 角色 prompt + [模型] 两条; 目录/项目快照文本都不在其中
        dir_text = loop._build_agent_directory()
        assert len(sys_before) == 2
        assert all(dir_text not in c for c in sys_before)
        assert all("[项目] " not in c for c in sys_before)

    def test_project_identity_is_user_snapshot(self, bus, registry):
        """ P0-1 (2026-08-14): [项目] 身份从 system 移出 → user 快照

        (worker 跨项目时项目消息变化不拖垮 system 前缀; 项目变化只 miss 项目+输入)。
        """
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        loop._current_project = "DemoLab-VLA"
        messages = loop._build_context([])
        proj_msgs = [m for m in messages if "[项目]" in m.content]
        assert len(proj_msgs) == 1
        assert proj_msgs[0].role == "user"
        assert "DemoLab-VLA" in proj_msgs[0].content
        assert not any(m.role == "system" and "[项目]" in m.content for m in messages)
        # 目录快照仍在项目之前 (位置固定, 命中范围最大化)
        idx_dir = next(i for i, m in enumerate(messages) if "[Agent 目录]" in m.content)
        idx_proj = next(i for i, m in enumerate(messages) if "[项目]" in m.content)
        idx_in = next(i for i, m in enumerate(messages) if m.role == "user" and "[Agent 目录]" not in m.content and "[项目]" not in m.content)
        assert idx_dir < idx_proj < idx_in

    def test_agent_directory_filters_terminated(self, bus, registry):
        """AD-1: 死亡 agent (terminated) 不进目录 (存在性认知只列活的)。"""
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        w = registry.spawn_worker("coding", "死代码手", manager_id="main")
        registry.transition(w.id, AgentStatus.TERMINATED)
        dir_text = loop._build_agent_directory()
        assert "死代码手" not in dir_text

    def test_agent_directory_includes_project(self, bus, registry):
        """AD-1: 项目绑定 agent 目录标注归属项目 (I-5 project 字段衔接)。"""
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend)
        registry.spawn_worker("research", "调研员", manager_id="main", project="DemoLab-VLA")
        dir_text = loop._build_agent_directory()
        assert "DemoLab-VLA" in dir_text

    def test_no_agents_empty_directory(self, bus, registry):
        """AD-1: 无 agent 时目录为空串 (不注入空节)。"""
        # registry fixture 已有 main — 清空 cache 模拟无 agent
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        registry._cache.clear()
        assert loop._build_agent_directory() == ""

    # P-4 (2026-08-06): 验证 _escalate_poison 上报 POISON_EVENT_DETECTED 到 System Bus
    def test_escalate_poison_publishes_to_system_bus(self, bus, registry):
        """构造 corrupt 事件 → drain → 断言 POISON_EVENT_DETECTED 落 bus。"""
        frontend = EventStreamHub()
        loop, gb = _make_loop(bus, registry, frontend, text="poison test")
        # 构造一个 fake corrupt 事件对象
        class FakeCorruptEvent:
            id = "evt_corrupt_001"
            payload = {"_corrupt_protocol": "bad_type_xyz"}
        fake_evt = FakeCorruptEvent()
        # 调上报
        loop._escalate_poison(fake_evt)
        # 查 bus 中是否落入了 POISON_EVENT_DETECTED
        # to_bus_event 将 payload.event_type pop 到 evt.type，查询时用 evt.type
        found = False
        for evt in bus.list_events(after_seq=0, limit=50):
            if getattr(evt, "type", "") == "POISON_EVENT_DETECTED":
                pl = evt.payload or {}
                if isinstance(pl, str):
                    import json
                    try: pl = json.loads(pl)
                    except Exception: continue
                assert pl.get("raw_event_id") == "evt_corrupt_001"
                assert pl.get("raw_type") == "bad_type_xyz"
                # source 是 main agent 实例 id (fixture 注册为 main_1), 非模板名 "main"
                assert pl.get("from_agent") == _main_agent(registry).id
                found = True
                break
        assert found, "POISON_EVENT_DETECTED 未落入 System Bus"

    def test_escalate_poison_system_bus_none_no_crash(self, bus, registry):
        """P-4: system_bus=None 时 _escalate_poison 不崩溃 (graceful no-op)。"""
        loop, _ = _make_loop(bus, registry, EventStreamHub())
        # 临时置空 system_bus
        loop.system_bus = None
        class FakeCorruptEvent:
            id = "evt_c_002"
            payload = {"_corrupt_protocol": "bad"}
        # 不应抛异常
        loop._escalate_poison(FakeCorruptEvent())


# ═══════════════════════════════════════════════════════════
# 54 §B: 首轮工具锚定 (dsh anchored-standard 移植) — 2026-08-14
# ═══════════════════════════════════════════════════════════

class _ToolRecordingEngine:
    """FakeEngine 变体: 记录每轮实际收到的 tools (验证锚定晋升)。"""

    def __init__(self, text="完成"):
        self.text = text
        self.calls: list[list[str] | None] = []

    def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
        self.calls.append([t["name"] for t in tools] if tools else None)
        return ModelResponse(content=self.text)


class TestToolBootstrap:
    """首轮工具锚定: 首轮只暴露锚定集, 首个 tool 往返后恢复全量。"""

    def _tool_schemas(self):
        return [{"name": "file_read", "description": "r"},
                {"name": "file_tree", "description": "t"},
                {"name": "shell", "description": "s"},
                {"name": "delegate_task", "description": "d"}]

    def test_first_round_uses_bootstrap_only(self):
        """首轮 (无 tool 往返) → 只暴露锚定集 file_read+shell。"""
        engine = _ToolRecordingEngine()
        ex = InteractionExecutor(bus=None, registry=None,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=engine, max_rounds=3)
        msgs = [ModelMessage(role="user", content="任务")]
        iloop.run(msgs, None, tools=self._tool_schemas(),
                  bootstrap_tools=["file_read", "shell"])
        assert engine.calls[0] == ["file_read", "shell"], engine.calls

    def test_after_first_tool_round_full_catalog_restored(self):
        """首轮出现 tool 往返后 → 下一轮恢复全量工具。"""
        engine = _ToolRecordingEngine()
        ex = InteractionExecutor(bus=None, registry=None,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=engine, max_rounds=3)
        msgs = [ModelMessage(role="user", content="任务")]
        # 模拟: 首轮模型调了 file_read (工具已执行 → messages 有 role=tool)
        # 用第二轮 engine 视角验证 — 直接在首轮后注入 tool 往返再跑
        iloop.run(msgs, None, tools=self._tool_schemas(),
                  bootstrap_tools=["file_read", "shell"])
        # FakeEngine 无 tool_calls, 首轮即 final; 手动模拟 tool 往返后再次 run
        msgs.append(ModelMessage(role="assistant", content="",
                                 tool_calls=[{"id": "c1", "name": "file_read",
                                              "arguments": {"path": "x"}}]))
        msgs.append(ModelMessage(role="tool", content="内容", tool_call_id="c1"))
        iloop.run(msgs, None, tools=self._tool_schemas(),
                  bootstrap_tools=["file_read", "shell"])
        # 已有 tool 往返 → 直接用全量
        assert engine.calls[-1] == ["file_read", "file_tree", "shell",
                                    "delegate_task"], engine.calls

    def test_no_bootstrap_when_none(self):
        """bootstrap_tools=None → 每轮全量 (旧行为, 不回归)。"""
        engine = _ToolRecordingEngine()
        ex = InteractionExecutor(bus=None, registry=None,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=engine, max_rounds=2)
        msgs = [ModelMessage(role="user", content="任务")]
        iloop.run(msgs, None, tools=self._tool_schemas(), bootstrap_tools=None)
        assert engine.calls[0] == ["file_read", "file_tree", "shell",
                                   "delegate_task"]

    def test_bootstrap_returns_none_without_tools(self):
        """tools=None 时锚定不崩 (收尾轮场景)。"""
        engine = _ToolRecordingEngine()
        ex = InteractionExecutor(bus=None, registry=None,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=engine, max_rounds=2)
        msgs = [ModelMessage(role="user", content="任务")]
        iloop.run(msgs, None, tools=None,
                  bootstrap_tools=["file_read", "shell"])
        assert engine.calls[0] is None

    def test_bootstrap_tools_method_env_off(self, bus, registry):
        """AGENT_BOOTSTRAP_TOOLS=0 → _bootstrap_tools() 返回 None (A/B 开关)。"""
        import os
        old = os.environ.get("AGENT_BOOTSTRAP_TOOLS")
        os.environ["AGENT_BOOTSTRAP_TOOLS"] = "0"
        try:
            loop, _ = _make_loop(bus, registry, EventStreamHub())
            assert loop._bootstrap_tools() is None
        finally:
            if old is None:
                os.environ.pop("AGENT_BOOTSTRAP_TOOLS", None)
            else:
                os.environ["AGENT_BOOTSTRAP_TOOLS"] = old

    def test_bootstrap_tools_method_default_on(self, bus, registry):
        """默认开启: _bootstrap_tools() 返回 [file_read, shell]。"""
        import os
        old = os.environ.get("AGENT_BOOTSTRAP_TOOLS")
        os.environ.pop("AGENT_BOOTSTRAP_TOOLS", None)
        try:
            loop, _ = _make_loop(bus, registry, EventStreamHub())
            bt = loop._bootstrap_tools()
            assert bt is not None
            assert "file_read" in bt and "shell" in bt
        finally:
            if old is not None:
                os.environ["AGENT_BOOTSTRAP_TOOLS"] = old


class TestPersonaBootstrap:
    """54 §B: persona 锚定 — 新会话用 RL 对齐短 persona, 有工具历史后恢复完整。"""

    def _loop_with_session(self, bus, registry, session_msgs):
        import tempfile
        from src.agent.session import AgentSession
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main")
        ex = InteractionExecutor(bus=bus, registry=registry,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=FakeEngine("ok"))
        sd = tempfile.mkdtemp(prefix="dsh_sess_")
        # 预置 session 内容
        sess = AgentSession(main.id, sd)
        sess.reset(session_msgs)
        sess.save()
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus,
                         frontend=EventStreamHub(), session_dir=sd)
        return loop

    def test_fresh_session_uses_bootstrap_persona(self, bus, registry):
        """无工具历史 → _should_bootstrap_persona() True, prompt 含 RL 英文 persona。"""
        loop = self._loop_with_session(bus, registry, [])
        assert loop._should_bootstrap_persona() is True
        bp = loop._load_bootstrap_prompt()
        assert "You are a helpful software engineer assistant" in bp
        assert "main coordinating agent" in bp
        assert "full tool catalog" in bp

    def test_session_with_tool_history_uses_full_prompt(self, bus, registry):
        """有工具往返历史 → 不锚定 (完整中文角色 prompt)。"""
        loop = self._loop_with_session(bus, registry, [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "name": "file_read",
                             "arguments": {"path": "x"}}]},
            {"role": "tool", "content": "data", "tool_call_id": "c1"},
        ])
        assert loop._should_bootstrap_persona() is False
        full = loop._load_system_prompt()
        assert full and "主协调" in full

    def test_bootstrap_persona_env_off(self, bus, registry):
        """AGENT_BOOTSTRAP_PROMPT=0 → 不锚定。"""
        import os
        old = os.environ.get("AGENT_BOOTSTRAP_PROMPT")
        os.environ["AGENT_BOOTSTRAP_PROMPT"] = "0"
        try:
            loop = self._loop_with_session(bus, registry, [])
            assert loop._should_bootstrap_persona() is False
        finally:
            if old is None:
                os.environ.pop("AGENT_BOOTSTRAP_PROMPT", None)
            else:
                os.environ["AGENT_BOOTSTRAP_PROMPT"] = old


class TestAutoSummaryBatch:
    """ 2026-08-15 (用户拍板「完成一个大任务再汇报」): 自动汇报合并 —

    每任务输出先累积, 空闲边界 (距最后任务输入 ≥ SUMMARY_FLUSH_IDLE_S) /
    累积超限 (SUMMARY_FLUSH_MAX) / compact (force) 才合并为一条 MEMORY_SUMMARY。
    曾每任务一条 → 密集交互刷屏 (8-15 实测 80 条/天)。
    """

    @staticmethod
    def _mem_summaries(bus):
        return [e for e in bus.list_events(after_seq=0, limit=100, order="desc",
                                           include_deltas=False)
                if getattr(e, "type", "") == "MEMORY_SUMMARY"]

    def test_batched_at_idle_boundary(self, bus, registry):
        """2 条任务 → 空闲边界合并为 1 条汇报 (workflow_to_seq 取最大)。"""
        import time
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        loop, _ = _make_loop(bus, registry, frontend, text="回复内容")
        loop.SUMMARY_FLUSH_IDLE_S = 0  # 空闲即边界 (测试加速)
        for i in range(2):
            bus.publish_standard(StandardEvent(
                source="human", target="main", type=EventType.human_request, priority=3,
                payload={"content": f"任务 {i}"}))
        # 2 轮处理 (每轮 drain 1 个任务触发, 其余留轮) + 1 轮空闲 (drain 空 → flush)
        assert loop.run_once() == 2  # drain 2 条 (处理 1 + 留 1)
        assert loop.run_once() == 1  # drain 1 条
        assert loop.run_once() == 0  # 空 → 空闲边界 flush
        # 累积已清空, 合并任务已入异步队列
        assert not loop._summary_pending
        # 等后台总结线程发布 (FakeEngine 立即返回)
        for _ in range(100):
            if self._mem_summaries(bus):
                break
            time.sleep(0.02)
        ms = self._mem_summaries(bus)
        assert len(ms) == 1, f"2 个小任务应合并为 1 条汇报, 实际 {len(ms)}"
        pl = ms[0].payload
        assert pl.get("trigger") == "auto"
        assert pl.get("summary"), "总结内容非空"
        # (workflow_to_seq 依赖生产回复落 bus 路径的 _track_seq; 测试 frontend
        #  直推路径不 track → seq=0, 取最大逻辑由 test_merged_workflow_to_seq 覆盖)

    def test_merged_workflow_to_seq_takes_max(self, bus, registry):
        """合并窗口内 workflow_to_seq 取最大 (memory 增量窗口不重不漏)。"""
        import time
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend, text="回复内容")
        loop._summary_pending[""] = [("任务A 输出", 5), ("任务B 输出", 9)]
        loop._last_task_ts = time.time()
        loop._maybe_flush_summary(force=True)
        assert not loop._summary_pending
        for _ in range(100):
            if self._mem_summaries(bus):
                break
            time.sleep(0.02)
        ms = self._mem_summaries(bus)
        assert len(ms) == 1
        assert ms[0].payload.get("workflow_to_seq") == 9, "水位应取窗口内最大 seq"

    def test_memory_manager_does_not_consume_summary(self, bus, registry):
        """ 2026-08-16 循环事故+竞态修复: memory_manager 的 AgentLoop **不再
        消费 MEMORY_SUMMARY** — 写库+ACK 完全归 MemoryWritePipeline (唯一消费者)。
        曾 AgentLoop 消费 → 收条循环 (调 LLM 发收条给 main) + 抢先置 done →
        pipeline 读不到 → 记忆不入库。生产 ev_types 不含 MEMORY_SUMMARY。
        """
        import tempfile
        from src.agent.models import AgentStatus
        mm = registry.register_core("memory_manager", "记忆管理", manager_id="main")
        registry.transition(mm.id, AgentStatus.READY)

        class BoomEngine(FakeEngine):
            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                raise AssertionError("MEMORY_SUMMARY 不归 AgentLoop, 不得调 LLM")

        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        # 生产配置: ev_types 不含 MEMORY_SUMMARY (daemon._agent_loop_params)
        gb = GroupBus(bus, "memory_manager", mm.id,
                      event_types={"human_request", "agent_delegate",
                                   "agent_report", "approval"})
        ex = InteractionExecutor(bus=bus, registry=registry,
                                 permissions=PermissionMatrix())
        iloop = InteractionLoop(executor=ex, api_engine=BoomEngine())
        loop = AgentLoop(agent=mm, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=frontend,
                         session_dir=tempfile.mkdtemp(prefix="dsh_sess_"))
        bus.publish_standard(StandardEvent(
            source="main@Axiom", target=None, type=EventType.system_event,
            priority=3, payload={"event_type": "MEMORY_SUMMARY",
                                 "summary": "测试汇报", "trigger": "auto"}))
        handled = loop.run_once()
        assert handled == 0, "MEMORY_SUMMARY 不归 AgentLoop 消费 (留给 pipeline)"
        assert len(received) == 0, "不得回复收条"
        # 事件保持 pending — pipeline (consumer="memory_manager") 唯一消费
        leftover = gb.drain()
        assert not any("MEMORY_SUMMARY" in str(getattr(e.type, "value", e.type))
                       for e in leftover), "AgentLoop 不碰 MEMORY_SUMMARY"

    def test_main_ignores_memory_manager_receipt(self, bus, registry):
        """ 2026-08-16 循环事故修复: main 对 memory-manager 的收条类
        TASK_PHASE_COMPLETE 静默 ack (不调 LLM 不进 Session) — 曾 main 每轮处理
        收条调 LLM (Session 膨胀 604KB → 400) + 反复 delegate → 循环。
        worker 委派完成通知 (source=coding 等) 不受影响。
        """
        import tempfile
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        main = _main_agent(registry)
        gb = GroupBus(bus, "main", "main",
                      event_types={"human_request", "TASK_PHASE_COMPLETE"})
        ex = InteractionExecutor(bus=bus, registry=registry,
                                 permissions=PermissionMatrix())

        class BoomEngine(FakeEngine):
            def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
                raise AssertionError("memory-manager 收条不得调用 LLM")

        iloop = InteractionLoop(executor=ex, api_engine=BoomEngine())
        loop = AgentLoop(agent=main, group_bus=gb, interaction_loop=iloop,
                         registry=registry, system_bus=bus, frontend=frontend,
                         session_dir=tempfile.mkdtemp(prefix="dsh_sess_"))
        bus.publish_standard(StandardEvent(
            source="memory-manager@Axiom", target="main",
            type=EventType.agent_report, priority=2,
            payload={"event_type": "TASK_PHASE_COMPLETE",
                     "task_id": "mm-1", "agent": "memory-manager@Axiom",
                     "phase": "task", "summary": "收到 main@Axiom MEMORY_SUMMARY (seq 758200)"}))
        handled = loop.run_once()
        assert handled == 1
        assert len(received) == 0, "收条不得回复"
        # 收条原文直写 Session (不调 LLM) — main 下次任务能看到 memory 已入库
        assert loop._session.messages, "收条应进 Session (保感知, 防 LLM 循环)"
        assert any("记忆收条" in str(m.get("content") or "")
                   for m in loop._session.messages)
        leftover = gb.drain()
        assert not any("TASK_PHASE_COMPLETE" in str(getattr(e.type, "value", e.type))
                       for e in leftover), "收条应已 ack"

    def test_not_flushed_while_active(self, bus, registry):
        """大任务未结束 (仍在活跃期) → 不 flush, 汇报延迟到边界。"""
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend, text="回复内容")
        loop.SUMMARY_FLUSH_IDLE_S = 3600   # 活跃期长 (60 分钟)
        loop.SUMMARY_FLUSH_MAX = 100       # 不触发上限
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "任务 1"}))
        assert loop.run_once() == 1
        assert loop.run_once() == 0  # drain 空 → 检查 flush → 活跃期未到 → 不 flush
        assert len(loop._summary_pending) == 1, "活跃期汇报应继续累积"
        assert loop._summary_queue.empty(), "活跃期不得入队总结"
        assert self._mem_summaries(bus) == [], "活跃期不得发布 MEMORY_SUMMARY"

    def test_flushed_on_cap(self, bus, registry):
        """持续活跃 (空闲边界不来) → 累积超限强制 flush (防永不汇报)。"""
        import time
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend, text="回复内容")
        loop.SUMMARY_FLUSH_IDLE_S = 3600  # 空闲边界不来
        loop.SUMMARY_FLUSH_MAX = 2        # 2 条即强制
        for i in range(3):
            bus.publish_standard(StandardEvent(
                source="human", target="main", type=EventType.human_request, priority=3,
                payload={"content": f"任务 {i}"}))
        for _ in range(3):
            loop.run_once()
        assert loop.run_once() == 0  # drain 空 → 超限 → 强制 flush
        assert not loop._summary_pending
        for _ in range(100):
            if self._mem_summaries(bus):
                break
            time.sleep(0.02)
        assert len(self._mem_summaries(bus)) == 1, "超限后应合并为 1 条"

    def test_force_flush_on_compact(self, bus, registry):
        """compact 边界 → force flush (压缩前固话已完成经验)。"""
        import time
        frontend = EventStreamHub()
        loop, _ = _make_loop(bus, registry, frontend, text="回复内容")
        loop.SUMMARY_FLUSH_IDLE_S = 3600
        loop.SUMMARY_FLUSH_MAX = 100
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "任务 1"}))
        assert loop.run_once() == 1
        assert loop._summary_pending, "汇报应已累积"
        loop._maybe_flush_summary(force=True)  # compact 路径同款调用
        assert not loop._summary_pending, "force flush 应清空累积"
        for _ in range(100):
            if self._mem_summaries(bus):
                break
            time.sleep(0.02)
        assert len(self._mem_summaries(bus)) == 1
