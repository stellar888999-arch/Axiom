"""


根因: delegate_task 曾发布 payload.event_type="TASK_CREATED" + source=目标 + target=None:
  ① Scheduler (域类型 TASK_CREATED 消费者) 截胡, 误判成"目标 agent 想 spawn 默认模板
     coding" → 权限拒绝 → TASK_ESCALATED + ack-failed → 事件死亡, worker 从未收到任务;
  ② 广播 (target=None) + worker GroupBus 域类型不匹配 → 任何消费者都收不到。
修复: delegate_task → 协议类型 agent_delegate + target=目标 agent 定向路由。
本测试锁定: 委托信封 / Scheduler 不截胡 / 目标 worker 收到 / 其他 worker 收不到 /
collab 广播不泄漏到 worker / main 收到 worker 生命周期事件 / TaskExecutor codex 降级。

覆盖文件: src/interaction/executor.py + src/worker/task_executor.py + src/daemon.py。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.agent.permissions import PermissionMatrix
from src.events.group_bus import GroupBus
from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event
from src.interaction.executor import InteractionExecutor


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")  # id="main", template=main
    coding = reg.spawn_worker("coding", "代码手", manager_id="main")   # coding_1
    research = reg.spawn_worker("research", "调研员", manager_id="main")  # research_1
    for a in (coding, research):
        try:
            reg.transition(a.id, AgentStatus.READY)
        except ValueError:
            pass
    return reg


@pytest.fixture
def executor(bus: SQLiteEventBus, registry: AgentRegistry) -> InteractionExecutor:
    return InteractionExecutor(bus=bus, registry=registry,
                               permissions=PermissionMatrix())


def _by_template(registry, template: str):
    for a in registry.list_agents():
        if a.template_id == template:
            return a
    raise AssertionError(f"{template} not found")


# ── 1. 委托信封: 协议类型 agent_delegate + source=派发者 + target=目标 ──

class TestDelegateEnvelope:
    def test_envelope_is_protocol_type_targeted(self, executor, registry, bus):
        main = registry.get("main")
        coding = _by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "部署 Qwen2.5-VL-3B",
                           "accept": ["能跑起来"]}},
            main)
        assert r.success, r.error
        evts = bus.list_events()
        delegate = [e for e in evts if e.type == "agent_delegate"]
        assert len(delegate) == 1, f"期望 1 条 agent_delegate, 实得 {[e.type for e in evts]}"
        d = delegate[0]

        assert d.type == "agent_delegate"
        assert d.protocol_type is None  # 纯协议事件 (无域事件)
        assert "event_type" not in (d.payload or {})
        # source = 派发者, target = 目标 agent (定向路由)
        assert d.source == "main"
        assert d.target == coding.id
        # 任务内容完整
        assert d.payload["content"] == "部署 Qwen2.5-VL-3B"
        assert d.payload["task_id"]
        assert d.payload["agent_id"] == coding.id
        assert d.payload["accept"] == ["能跑起来"]

    def test_research_delegates_own_sub_worker_ok(self, executor, registry, bus):
        """research 派发给自己的子 worker (sub_research) → 定向可达。"""
        research = _by_template(registry, "research")
        sub = registry.spawn_worker("sub_research", "子调研", manager_id=research.id)
        registry.transition(sub.id, AgentStatus.READY)
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": sub.id, "requirement": "查 arxiv"}},
            research)
        assert r.success, r.error
        evts = bus.list_events()
        d = [e for e in evts if e.type == "agent_delegate"][-1]
        assert d.source == research.id
        assert d.target == sub.id


# ── 2. Scheduler 不截胡; 目标 worker 收到; 其他 worker 收不到 ──

WORKER_EV_TYPES = {"human_request", "agent_delegate", "agent_report", "approval"}
SCHEDULER_EV_TYPES = {"TASK_CREATED", "REVIEW_REQUEST", "AGENT_SLEEP"}
SCHEDULER_CAPS = {"scheduler", "review", "coordinate", "decision", "planning"}


class TestDelegateRouting:
    def _delegate(self, executor, registry, bus) -> str:
        main = registry.get("main")
        coding = _by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "部署模型"}},
            main)
        assert r.success, r.error
        return coding.id

    def test_scheduler_does_not_consume_delegate(self, executor, registry, bus):
        coding_id = self._delegate(executor, registry, bus)
        # Scheduler 过滤器 (runtime.py step) 只认域类型 TASK_CREATED/REVIEW_REQUEST/AGENT_SLEEP
        seen = bus.consume("scheduler", capabilities=SCHEDULER_CAPS,
                           event_types=SCHEDULER_EV_TYPES)
        assert seen == [], f"Scheduler 不应消费 agent_delegate, 实得 {[e.type for e in seen]}"

    def test_target_worker_group_bus_receives(self, executor, registry, bus):
        coding = _by_template(registry, "coding")
        self._delegate(executor, registry, bus)
        gb = GroupBus(bus, "coding", coding.id, event_types=WORKER_EV_TYPES)
        stream = gb.drain()
        assert len(stream) == 1, f"目标 worker 应收到 1 条委托, 实得 {len(stream)}"
        assert stream[0].type.value == "agent_delegate"
        assert stream[0].payload.get("content") == "部署模型"
        gb.ack_all(stream)

    def test_other_worker_group_bus_not_receive(self, executor, registry, bus):
        coding = _by_template(registry, "coding")
        research = _by_template(registry, "research")
        self._delegate(executor, registry, bus)
        # 其他 worker 的 GroupBus: 同过滤器, 但 target 不是自己 → 路由不匹配
        gb_other = GroupBus(bus, "research", research.id, event_types=WORKER_EV_TYPES)
        assert gb_other.drain() == []

    def test_collab_task_created_broadcast_not_leak_to_workers(self, bus, registry):
        """编排器路径 (域事件 TASK_CREATED 广播) 只归 Scheduler — worker 过滤器不匹配。"""
        coding = _by_template(registry, "coding")
        bus.publish(make_event(
            "TASK_CREATED", source="main", priority=4,
            payload={"task_id": "c_001-t1", "title": "改代码",
                     "description": "修 bug", "assignee_template": "coding",
                     "collab_id": "c_001"}))
        # Scheduler 过滤器 → 匹配 (协作链不受影响)
        seen = bus.consume("scheduler", capabilities=SCHEDULER_CAPS,
                           event_types=SCHEDULER_EV_TYPES)
        assert [e.type for e in seen] == ["TASK_CREATED"]
        # worker GroupBus → 不匹配 (防广播泄漏给所有 worker → 多 agent 重复执行)
        gb = GroupBus(bus, "coding", coding.id, event_types=WORKER_EV_TYPES)
        assert gb.drain() == []


# ── 3. main 收到 worker 生命周期事件 (daemon _agent_loop_params 回归) ──

MAIN_EV_TYPES = {"human_request", "TASK_ESCALATED", "AGENT_FAILED", "TASK_PHASE_COMPLETE"}


class TestMainSeesWorkerLifecycle:
    def test_main_receives_escalated(self, bus):
        """TASK_ESCALATED (广播, Scheduler 权限拒绝时发) → main GroupBus 可达。"""
        bus.publish(make_event(
            "TASK_ESCALATED", source="research_1", priority=5,
            payload={"task_id": "t1", "from_agent": "research_1",
                     "template": "coding", "reason": "无权 spawn coding"}))
        gb = GroupBus(bus, "main", "main", event_types=MAIN_EV_TYPES,
                      target_aliases={"main"})
        stream = gb.drain()
        assert [s.payload.get("event_type") for s in stream] == ["TASK_ESCALATED"]
        gb.ack_all(stream)

    def test_main_receives_phase_complete_and_failed(self, bus):
        bus.publish(make_event(
            "TASK_PHASE_COMPLETE", source="coding_1", target="main", priority=2,
            payload={"task_id": "t1", "agent": "coding_1", "phase": "done",
                     "summary": "完成", "success": True, "result_summary": "ok"}))
        bus.publish(make_event(
            "AGENT_FAILED", source="coding_1", target="main", priority=5,
            payload={"task_id": "t2", "agent": "coding_1",
                     "failure_summary": "失败", "reflection": "r",
                     "confidence": 0.0, "attempts": 1}))
        gb = GroupBus(bus, "main", "main", event_types=MAIN_EV_TYPES,
                      target_aliases={"main"})
        stream = gb.drain()
        got = sorted(s.payload.get("event_type") for s in stream)
        assert got == ["AGENT_FAILED", "TASK_PHASE_COMPLETE"]
        gb.ack_all(stream)


# ── 4. TaskExecutor codex 缺失 → 降级转交 worker AgentLoop ──

class TestTaskExecutorFallback:
    def test_codex_missing_falls_back_to_agent_loop(self, monkeypatch, tmp_path, bus, registry):
        from src.worker.task_executor import TaskExecutor

        coding = _by_template(registry, "coding")
        ex = TaskExecutor(project_root=tmp_path, max_workers=2)
        monkeypatch.setattr(TaskExecutor, "_codex_available",
                            staticmethod(lambda: False))
        payload = {"task_id": "c_001-t1", "title": "部署 Qwen2.5-VL-3B",
                   "description": "下载并本地测试模型", "accept": ["能跑起来"],
                   "collab_id": "c_001"}
        ex._run(coding, payload, registry, bus)

        evts = bus.list_events()
        delegate = [e for e in evts if e.type == "agent_delegate"]
        assert len(delegate) == 1, f"应降级发布 1 条 agent_delegate, 实得 {len(delegate)}"
        d = delegate[0]
        assert d.target == coding.id
        assert d.payload["task_id"] == "c_001-t1"
        assert d.payload["fallback_reason"]
        # 不落 AGENT_FAILED (任务链不死亡)
        assert not [e for e in evts if e.type == "AGENT_FAILED"]
        # worker 保持 READY (AgentLoop 只接非 TERMINATED)
        cur = registry.get(coding.id)
        assert cur is not None and cur.status == AgentStatus.READY

    def test_codex_available_no_fallback(self, monkeypatch, tmp_path, bus, registry):
        """codex 可用时走原路径 (不发布降级事件) — 用 stub 执行器验证不降级。"""
        from src.worker.task_executor import TaskExecutor

        coding = _by_template(registry, "coding")
        ex = TaskExecutor(project_root=tmp_path, max_workers=2)
        monkeypatch.setattr(TaskExecutor, "_codex_available",
                            staticmethod(lambda: True))

        def _fake_execute(self, task_text, project, worker, payload):
            return {"success": True, "output": "stub ok", "error": "",
                    "files_changed": [], "worktree_path": "", "duration_s": 0.1,
                    "model": "", "usage": {}}

        monkeypatch.setattr(TaskExecutor, "_execute_via_codex", _fake_execute)
        ex._run(coding, {"task_id": "t1", "title": "改代码"}, registry, bus)
        evts = bus.list_events()
        assert not [e for e in evts if e.type == "agent_delegate"]
        # 成功 → TASK_PHASE_COMPLETE (原 _succeed 路径)
        assert [e.type for e in evts if e.type == "TASK_PHASE_COMPLETE"]

    def test_codex_missing_worker_stays_ready_for_loop(self, monkeypatch, tmp_path, bus, registry):
        """降级后 worker 的 GroupBus 能消费到委托 (定向 + 协议类型) — AgentLoop 可执行。"""
        from src.worker.task_executor import TaskExecutor

        coding = _by_template(registry, "coding")
        ex = TaskExecutor(project_root=tmp_path, max_workers=2)
        monkeypatch.setattr(TaskExecutor, "_codex_available",
                            staticmethod(lambda: False))
        ex._run(coding, {"task_id": "t1", "title": "部署模型"}, registry, bus)
        gb = GroupBus(bus, "coding", coding.id, event_types=WORKER_EV_TYPES)
        stream = gb.drain()
        assert len(stream) == 1
        assert stream[0].type.value == "agent_delegate"
        assert stream[0].payload.get("title") == "部署模型"


# ── 5. 全 agent 家族覆盖 (用户实测反馈: memory agent 收不到别的 agent 的汇报) ──

def _spawn(registry, template: str, name: str, manager_id: str = "main"):
    """spawn + READY — worker 模板用 spawn_worker, static_core (planner/memory_manager) 用 register_core。"""
    from src.agent.models import AgentPool, AgentStatus
    tpl = registry.templates[template]
    if tpl.pool == AgentPool.STATIC_CORE:
        ag = registry.register_core(template, name, manager_id=manager_id)
    else:
        ag = registry.spawn_worker(template, name, manager_id=manager_id)
    registry.transition(ag.id, AgentStatus.READY)
    return ag


def _real_gb(bus, agent):
    """按 daemon `_agent_loop_params` 的**生产配置**建 GroupBus —
    测试即验证 daemon 实际给该 agent 配的过滤器, 而非测试里的硬编码副本。"""
    from src.daemon import _agent_loop_params
    p = _agent_loop_params(agent)
    return GroupBus(bus, agent.template_id, agent.id,
                    event_types=p["event_types"],
                    target_aliases=p["target_aliases"],
                    project=p["project"])


class TestAgentFamilyCoverage:
    """管理组收子 worker 汇报/委派 + 全部 worker 模板收委派 (2026-08-13 补全)。

    用户实测反馈: "memory agent 根本收不到别的 agent 的汇报" — 覆盖:
    memory_manager ← archiver 汇报 (report_result 全链路) + escalate + 委派;

    research ← sub_research 汇报; 全 worker 模板 ← 委派。
    """

    def test_memory_manager_receives_archiver_report(self, executor, registry, bus):
        """E2E: archiver (manager=memory_manager) 走 report_result 汇报 → memory_manager 收到。"""
        mm = _spawn(registry, "memory_manager", "记忆官")
        archiver = _spawn(registry, "archiver", "归档手", manager_id=mm.id)
        r = executor.execute(
            {"id": "c", "name": "report_result",
             "arguments": {"agent_id": archiver.id, "result_summary": "归档完成",
                           "success": True}},
            archiver)
        assert r.success, r.error
        gb = _real_gb(bus, mm)
        stream = gb.drain()
        reports = [s for s in stream if s.payload.get("event_type") == "TASK_PHASE_COMPLETE"]
        assert len(reports) == 1, f"memory_manager 应收到 archiver 汇报, 实得 {[s.payload.get('event_type') for s in stream]}"
        assert reports[0].source == archiver.id
        assert reports[0].target == mm.id
        gb.ack_all(stream)

    def test_memory_manager_receives_archiver_escalation(self, registry, bus):
        mm = _spawn(registry, "memory_manager", "记忆官")
        archiver = _spawn(registry, "archiver", "归档手", manager_id=mm.id)
        bus.publish(make_event(
            "TASK_ESCALATED", source=archiver.id, target=mm.id, priority=5,
            payload={"task_id": "t1", "from_agent": archiver.id,
                     "template": "archiver", "reason": "超权限"}))
        gb = _real_gb(bus, mm)
        stream = gb.drain()
        assert [s.payload.get("event_type") for s in stream] == ["TASK_ESCALATED"]
        gb.ack_all(stream)

    def test_memory_manager_receives_delegated_task(self, executor, registry, bus):
        mm = _spawn(registry, "memory_manager", "记忆官")
        main = registry.get("main")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": mm.id, "requirement": "整理经验"}},
            main)
        assert r.success, r.error
        gb = _real_gb(bus, mm)
        stream = gb.drain()
        assert len(stream) == 1
        assert stream[0].type.value == "agent_delegate"
        assert stream[0].payload.get("content") == "整理经验"
        gb.ack_all(stream)

    def test_planner_receives_delegated_task_and_worker_report(self, executor, registry, bus):
        """planner 可 delegate (角色矩阵) → 委派可达 + 子 worker 汇报可达
        ( 2026-08-13 补: planner 曾无 _COLLAB_STATUS → 汇报收不到)。"""
        planner = _spawn(registry, "planner", "规划官")
        main = registry.get("main")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": planner.id, "requirement": "分解任务"}},
            main)
        assert r.success, r.error
        gb = _real_gb(bus, planner)
        stream = gb.drain()
        assert [s.type.value for s in stream] == ["agent_delegate"]
        gb.ack_all(stream)
        # planner 的子 worker 汇报 → planner 收到 (新 _COLLAB_STATUS)
        sub = _spawn(registry, "coding", "规划下属", manager_id=planner.id)
        r2 = executor.execute(
            {"id": "c2", "name": "report_result",
             "arguments": {"agent_id": sub.id, "result_summary": "子任务完成"}},
            sub)
        assert r2.success, r2.error
        gb2 = _real_gb(bus, planner)
        stream2 = gb2.drain()
        assert [s.payload.get("event_type") for s in stream2] == ["TASK_PHASE_COMPLETE"]
        gb2.ack_all(stream2)

    def test_research_receives_sub_research_report(self, executor, registry, bus):
        research = _by_template(registry, "research")
        sub = _spawn(registry, "sub_research", "子调研", manager_id=research.id)
        r = executor.execute(
            {"id": "c", "name": "report_result",
             "arguments": {"agent_id": sub.id, "result_summary": "查到了"}},
            sub)
        assert r.success, r.error
        gb = _real_gb(bus, research)
        stream = gb.drain()
        assert [s.payload.get("event_type") for s in stream] == ["TASK_PHASE_COMPLETE"]
        gb.ack_all(stream)

    def test_memory_manager_receives_memory_summary(self, executor, registry, bus):
        """ 2026-08-13 (用户实测: 问 memory agent 说什么都没收到) +  2026-08-16
        竞态回归修复: MEMORY_SUMMARY 归 **MemoryWritePipeline 唯一消费**
        (consumer="memory_manager") — AgentLoop 不再消费 (ev_types 移除, 收条循环
        根治; 曾 AgentLoop 抢先置 done → pipeline 读不到 → 记忆不入库)。
        ① auto (make_event) ② manual (report_memory 工具) 两条路径都归 pipeline;
        memory_manager 的 AgentLoop 收不到; research 也收不到。"""
        mm = _spawn(registry, "memory_manager", "记忆官")
        research = _by_template(registry, "research")
        # ① auto: 任务结束的自动汇报 (make_event)
        bus.publish(make_event(
            "MEMORY_SUMMARY", source="coding_1", priority=3,
            payload={"summary": "踩坑: API 429 要退避", "trigger": "auto"}))
        # ② manual: report_memory 工具 (publish_standard, protocol system_event)
        coding = _by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "report_memory",
             "arguments": {"summary": "缓存命中率 96%"}},
            coding)
        assert r.success, r.error
        # ① AgentLoop (生产配置) 不消费 MEMORY_SUMMARY
        gb = _real_gb(bus, mm)
        stream = gb.drain()
        got = [s.payload.get("event_type") for s in stream]
        assert "MEMORY_SUMMARY" not in got, f"AgentLoop 不得消费 MEMORY_SUMMARY, 实得 {got}"
        # ② pipeline (consumer="memory_manager") 是唯一消费者 — 两条都能读到
        evts = bus.consume("memory_manager", capabilities={"memory"},
                           event_types={"MEMORY_SUMMARY"})
        assert len(evts) == 2, f"pipeline 应收到 2 条 MEMORY_SUMMARY, 实得 {len(evts)}"
        # ③ research 收不到 (非 memory 总闸)
        gb_r = _real_gb(bus, research)
        assert gb_r.drain() == []

    def test_all_worker_templates_receive_delegated_tasks(self, executor, registry, bus):
        """全部 worker 模板 (archiver/sub_research/experiment/reviewer/coding) 都能收到委派。"""
        main = registry.get("main")
        for tpl in ("archiver", "sub_research", "experiment", "reviewer", "coding"):
            w = _spawn(registry, tpl, f"{tpl}-测试")
            r = executor.execute(
                {"id": f"c-{tpl}", "name": "delegate_task",
                 "arguments": {"agent_id": w.id, "requirement": f"任务-{tpl}"}},
                main)
            assert r.success, r.error
            gb = _real_gb(bus, w)
            stream = gb.drain()
            assert len(stream) == 1, f"{tpl} 应收到委派"
            assert stream[0].type.value == "agent_delegate"
            assert stream[0].payload.get("content") == f"任务-{tpl}"
            gb.ack_all(stream)


# ── 6. 2026-08-13 审计 P0 修复回归 ─────────────────────────────

class TestTaskExecutorFailTrackerLeak:
    """ 审计 P0: _fail_trackers 曾无界增长 (失败任务只增不减)。
    修复 = 容量封顶 (512, 最旧驱逐) — 跨提交失败跟踪升级语义保留
    (见 test_deepseek_service::test_task_executor_failure_tracks_and_escalates)。"""

    def test_fail_tracker_bounded_by_cap(self, registry, tmp_path):
        from src.worker.task_executor import TaskExecutor

        ex = TaskExecutor(project_root=tmp_path, max_workers=2)
        coding = _by_template(registry, "coding")
        # 直接调 _track_failure 模拟大量不同失败任务 — 超 512 后最旧驱逐
        for i in range(600):
            ex._track_failure(f"t-{i}", coding, "fail")
        assert len(ex._fail_trackers) <= 512
        # 最旧的被驱逐, 最新的保留 (dict 保插入序)
        assert "t-0" not in ex._fail_trackers
        assert "t-599" in ex._fail_trackers

    def test_fail_tracker_still_escalates_same_task(self, registry, tmp_path):
        """跨提交跟踪语义不受封顶影响: 同一任务两次失败 → attempts=2 + C 反思。"""
        from src.worker.task_executor import TaskExecutor

        ex = TaskExecutor(project_root=tmp_path, max_workers=2)
        coding = _by_template(registry, "coding")
        a1, r1 = ex._track_failure("t-esc", coding, "失败")
        assert a1 == 1 and "R4 StormBreaker" not in r1
        a2, r2 = ex._track_failure("t-esc", coding, "失败")
        assert a2 == 2 and "R4 StormBreaker" in r2 and "禁止原样重试" in r2


class TestAgentDirectoryCache:
    """ 审计 P0: Agent 目录曾每轮实时重建 → 改写第 2 条 system 前缀 → 前缀缓存
    miss。现按稳定事实键缓存, 事实未变复用文本。"""

    def _make_loop(self, agents):
        import threading
        from types import SimpleNamespace

        from src.agent.loop import AgentLoop

        reg = SimpleNamespace(list_agents=lambda: agents)
        agent = SimpleNamespace(id="main_1", template_id="main",
                                manager_id="main", model_hint="flash")
        return AgentLoop(agent=agent, group_bus=None, interaction_loop=None,
                         registry=reg, system_bus=None, cooldown=0.01,
                         stop_event=threading.Event())

    @staticmethod
    def _agent(i, tpl, model_hint="flash", project="", mgr="main", status="ready"):
        from types import SimpleNamespace
        return SimpleNamespace(id=i, template_id=tpl, project=project,
                               model_hint=model_hint, manager_id=mgr,
                               status=SimpleNamespace(value=status))

    def test_cached_until_facts_change(self):
        agents = [self._agent("coding_1", "coding"),
                  self._agent("research_1", "research")]
        loop = self._make_loop(agents)
        t1 = loop._build_agent_directory()
        assert "coding_1" in t1
        # 事实未变 (含列表顺序变化) → 缓存命中, 文本一致
        t2 = loop._build_agent_directory()
        assert t2 == t1
        agents.reverse()
        assert loop._build_agent_directory() == t1
        # 事实变化 (新增 agent) → 重建
        agents.append(self._agent("main_1", "main", project="DemoLab"))
        t3 = loop._build_agent_directory()
        assert t3 != t1
        assert "main_1" in t3
        # 事实稳定后再次缓存
        assert loop._build_agent_directory() == t3

    def test_terminated_agents_filtered(self):
        """ 顺带修正: 曾 str(enum)=="terminated" 恒假 → terminated 从未被过滤。"""
        agents = [self._agent("coding_1", "coding"),
                  self._agent("dead_1", "coding", status="terminated")]
        loop = self._make_loop(agents)
        text = loop._build_agent_directory()
        assert "coding_1" in text
        assert "dead_1" not in text


class TestRunOnceAckSemantics:
    """ 审计 P1 (消息静默丢失): run_once 曾 finally 无条件成功 ack —
    LLM error/异常路径也把输入标 done → 消息"从未回复却已消费"永不重投。
    现: interrupted/error/异常 → failed ack (留审计不重投); 正常 → 成功 ack。"""

    def _loop(self, inputs, il):
        import threading
        from types import SimpleNamespace

        from src.agent.loop import AgentLoop

        class FakeGB:
            def __init__(self):
                self.acks = []

            def drain(self, limit=10):
                return inputs

            def ack_all(self, stream, failed=False):
                self.acks.append(failed)
                return len(stream)

            def ack(self, eid, failed=False):
                return True

        class FakeReg:
            def list_agents(self):
                return []

            def get(self, aid):
                return None

            def transition(self, *a, **k):
                pass

            def load_checkpoint(self, aid):
                return None

            def save_checkpoint(self, aid, data):
                pass

        gb = FakeGB()
        agent = SimpleNamespace(id="main_1", template_id="main",
                                manager_id="main", model_hint="flash")
        loop = AgentLoop(agent=agent, group_bus=gb, interaction_loop=il,
                         registry=FakeReg(), system_bus=None, cooldown=0.01,
                         stop_event=threading.Event())
        return loop, gb

    @staticmethod
    def _human_input():
        from src.interaction.protocol import EventType, StandardEvent
        return StandardEvent(source="human", target="main_1",
                             type=EventType.human_request,
                             payload={"content": "你好"})

    def test_exception_path_acks_failed(self):
        from types import SimpleNamespace

        class BoomIL:
            api_engine = None

            def run(self, *a, **k):
                raise RuntimeError("LLM down")

        loop, gb = self._loop([self._human_input()], BoomIL())
        try:
            loop.run_once()
        except RuntimeError:
            pass
        assert gb.acks == [True], f"异常路径应 failed ack, 实得 {gb.acks}"

    def test_error_result_acks_failed(self):
        from types import SimpleNamespace

        class ErrIL:
            api_engine = None

            def run(self, *a, **k):
                return SimpleNamespace(interrupted=False, error="API 401",
                                       final_text="", reasoning_content=None,
                                       reasoning_time_ms=0)

        loop, gb = self._loop([self._human_input()], ErrIL())
        assert loop.run_once() == 1
        assert gb.acks == [True], f"error 路径应 failed ack, 实得 {gb.acks}"

    def test_interrupted_acks_failed(self):
        from types import SimpleNamespace

        class IntIL:
            api_engine = None

            def run(self, *a, **k):
                return SimpleNamespace(interrupted=True)

        loop, gb = self._loop([self._human_input()], IntIL())
        assert loop.run_once() == 0
        assert gb.acks == [True], f"interrupted 应 failed ack, 实得 {gb.acks}"

    def test_normal_path_acks_success(self):
        from types import SimpleNamespace

        class OkIL:
            api_engine = None

            def run(self, *a, **k):
                return SimpleNamespace(interrupted=False, error="",
                                       final_text="好的", reasoning_content=None,
                                       reasoning_time_ms=0)

        loop, gb = self._loop([self._human_input()], OkIL())
        assert loop.run_once() == 1
        assert gb.acks == [False], f"正常路径应成功 ack, 实得 {gb.acks}"


class TestEventGroupOfIsolation:
    """ 2026-08-13 用户实测 (main 对话跨项目串线): `_event_group_of` 曾把隔离模板
    (main/planner/memory_manager, 每项目一个实例) 统一归 template → 项目 A/B 的 main
    事件都归 "main" → 单 SSE 连接下两个项目 main 视图共用同组 → 串线。
    修复: 隔离模板返回 agent id (每实例独立组); 全局 worker 保持 template 组。"""

    def _stub_registry(self):
        from types import SimpleNamespace
        agents = {
            "main_7": SimpleNamespace(id="main_7", template_id="main", project="A"),
            "main_9": SimpleNamespace(id="main_9", template_id="main", project="B"),
            "coding_1": SimpleNamespace(id="coding_1", template_id="coding", project=""),
            "memory-manager_1": SimpleNamespace(id="memory-manager_1",
                                                template_id="memory_manager", project="A"),
        }
        return SimpleNamespace(get=lambda aid: agents.get(aid))

    def _se(self, target, source, etype="human_request"):
        from src.interaction.protocol import EventType, StandardEvent
        return StandardEvent(source=source, target=target,
                             type=EventType(etype), payload={})

    def test_isolated_templates_map_to_instance_id(self):
        from src.server.api_server import _event_group_of
        reg = self._stub_registry()
        # 项目 A/B 的 main 各自独立组 — 不再共用 "main"
        assert _event_group_of(self._se("main_7", "human"), reg) == "main_7"
        assert _event_group_of(self._se("main_9", "human"), reg) == "main_9"
        assert _event_group_of(self._se("human", "main_9", "agent_report"), reg) == "main_9"
        assert _event_group_of(self._se("human", "memory-manager_1", "agent_report"), reg) == "memory-manager_1"

    def test_workers_stay_template_group(self):
        from src.server.api_server import _event_group_of
        reg = self._stub_registry()
        assert _event_group_of(self._se("coding_1", "human"), reg) == "coding"
        assert _event_group_of(self._se(None, "coding_1", "system_event"), reg) == "coding"

    def test_raw_group_name_passthrough(self):
        from src.server.api_server import _event_group_of
        reg = self._stub_registry()
        # 非实例 id (旧式 group 名/无 agent) → 原样
        assert _event_group_of(self._se("main", "human"), reg) == "main"
        assert _event_group_of(self._se(None, "system", "system_event"), reg) is None
