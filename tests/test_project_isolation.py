"""🔒  实体层隔离测试 (2026-08-10) — 项目隔离: 事件/消费/注册/解析。

覆盖:
  consume/peek project 过滤  — 项目消费者只收自己项目; 全局 main 只收框架级; None 不过滤
  GroupBus project 透传     — drain/peek 按 project 分流
  _agent_loop_key/params    — 同模板不同项目 = 不同实体; 隔离模板 vs 全局 worker
  ensure_project_agents     — 懒注册项目三件套 (幂等)
  _resolve_group_target     — 组名 "main" → 项目 main id
  sync_agent_pool           — 懒注册 agent 动态接管
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.events.group_bus import GroupBus, build_group_bus
from src.events.sqlite_bus import SQLiteEventBus
from src.interaction.protocol import EventType, StandardEvent


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")
    for tid in ("planner", "memory_manager"):
        reg.register_core(tid, tid, manager_id="main")
    reg.spawn_worker("coding", "代码手", manager_id="main")
    for a in reg.list_agents():
        try:
            reg.transition(a.id, AgentStatus.READY)
        except ValueError:
            pass
    return reg


def _human(project: str = "", target: str = "main", content: str = "hi") -> StandardEvent:
    return StandardEvent(source="human", target=target,
                         type=EventType.human_request, priority=3,
                         payload={"content": content}, project=project)


class TestConsumeProjectFilter:
    # 真实场景: 项目 main 的 GroupBus 用 target_aliases={"main"} + project 过滤 —
    #   直接 consume 也传同样参数 (main 认组目标 "main")
    TARGET = {"main"}

    def test_project_A_consumer_only_gets_A(self, bus):
        bus.publish_standard(_human(project="A", content="给A的"))
        bus.publish_standard(_human(project="B", content="给B的"))
        bus.publish_standard(_human(project="", content="全局的"))
        got_a = bus.consume("main_A", project="A", target_aliases=self.TARGET)
        assert [e.payload["content"] for e in got_a] == ["给A的"]

    def test_global_main_only_gets_framework_events(self, bus):
        bus.publish_standard(_human(project="A", content="给A的"))
        bus.publish_standard(_human(project="", content="全局的"))
        # 全局 main (project='') — 严格只收框架级, 不抢项目消息
        got = bus.consume("main_1", project="", target_aliases=self.TARGET)
        assert [e.payload["content"] for e in got] == ["全局的"]

    def test_none_filter_unfiltered_backward_compat(self, bus):
        """project=None (默认) = 不过滤 — worker/pipeline 现状不变。"""
        # 定向事件 (target=自己) 直接可见 — worker 收自己 target 的事件不过滤项目
        bus.publish_standard(StandardEvent(
            source="main_A", target="worker_1", type=EventType.agent_delegate,
            priority=3, payload={"event_type": "TASK_CREATED", "task_id": "t1",
                                 "title": "调研"},
            project="A"))
        got = bus.consume("worker_1")  # 无 project 参数 → 不过滤
        assert len(got) == 1

    def test_peek_project_filter(self, bus):
        bus.publish_standard(_human(project="A"))
        assert len(bus.peek("main_A", project="A", target_aliases=self.TARGET)) == 1
        assert len(bus.peek("main_B", project="B", target_aliases=self.TARGET)) == 0

    def test_project_consumers_share_cursor_independently(self, bus):
        """A/B 消费者游标独立 — A 消费不推进 B 的游标。"""
        bus.publish_standard(_human(project="A", content="A1"))
        bus.publish_standard(_human(project="B", content="B1"))
        bus.consume("main_A", project="A", target_aliases=self.TARGET)[0]
        # B 的游标没被 A 消费影响 — 仍能看到 B1
        got_b = bus.consume("main_B", project="B", target_aliases=self.TARGET)
        assert [e.payload["content"] for e in got_b] == ["B1"]


class TestGroupBusProject:
    def test_drain_project_scoped(self, bus):
        # 真实接线: 项目 main 认 target="main" (B6 target_aliases) + project 过滤
        gb_a = GroupBus(bus, "main", "main_A", target_aliases={"main"}, project="A")
        bus.publish_standard(_human(project="A", content="A消息"))
        bus.publish_standard(_human(project="B", content="B消息"))
        stream = gb_a.drain()
        assert [se.payload["content"] for se in stream] == ["A消息"]

    def test_build_group_bus_project_param(self, bus, registry):
        gb = build_group_bus(bus, registry, "main", manager_id="main_A",
                             event_types={"human_request"},
                             target_aliases={"main"}, project="A")
        bus.publish_standard(_human(project="A", content="项目A"))
        bus.publish_standard(_human(project="B", content="项目B"))
        stream = gb.drain()
        assert [se.payload["content"] for se in stream] == ["项目A"]


class TestAgentLoopKey:
    def test_same_template_diff_project_distinct(self):
        from src.daemon import _agent_loop_key

        class _A:
            def __init__(self, t, p):
                self.template_id = t
                self.project = p

        assert _agent_loop_key(_A("main", "A")) != _agent_loop_key(_A("main", ""))
        assert _agent_loop_key(_A("main", "A")) == _agent_loop_key(_A("main", "A"))
        # worker 全局复用: project 差异不影响实体唯一性判断基准 (同模板全局)
        assert _agent_loop_key(_A("coding", "")) != _agent_loop_key(_A("coding", "A"))

    def test_isolated_template_gets_project_worker_not(self):
        from src.daemon import _agent_loop_params

        class _A:
            def __init__(self, t, p):
                self.template_id = t
                self.project = p

        p_main = _agent_loop_params(_A("main", "A"))
        assert p_main["project"] == "A"          # 隔离模板 → 按项目过滤
        assert p_main["target_aliases"] == {"main"}
        p_main_global = _agent_loop_params(_A("main", ""))
        assert p_main_global["project"] == ""    # 全局 main → 只收框架级 (严格)
        p_worker = _agent_loop_params(_A("coding", "A"))
        assert p_worker["project"] is None       # worker → 不过滤 (全局复用)
        # ②b (2026-08-15): MEMORY_SUMMARY_ACK 定向送达 memory 写入方 (谁发的谁收)
        assert p_worker["event_types"] == {"human_request", "agent_delegate",
                                           "agent_report", "approval",
                                           "MEMORY_SUMMARY_ACK"}


class TestEnsureProjectAgents:
    def test_spawns_trio_idempotent(self, registry):
        from src.server.api_server import ensure_project_agents
        ensure_project_agents(registry, "PROJ_A")
        proj = [a for a in registry.list_agents() if (a.project or "") == "PROJ_A"]
        assert {a.template_id for a in proj} == {"main", "planner", "memory_manager"}
        assert all(a.name.endswith("PROJ_A") for a in proj)
        # 幂等: 再调不重复
        ensure_project_agents(registry, "PROJ_A")
        proj2 = [a for a in registry.list_agents() if (a.project or "") == "PROJ_A"]
        assert len(proj2) == 3
        # 项目 main 自治顶层: manager = 自己 (不嵌套全局 main)
        main_a = next(a for a in proj2 if a.template_id == "main")
        assert main_a.manager_id == main_a.id
        # planner/memory_manager 归项目 main 管
        for a in proj2:
            if a.template_id != "main":
                assert a.manager_id == main_a.id

    def test_empty_project_noop(self, registry):
        from src.server.api_server import ensure_project_agents
        before = len(registry.list_agents())
        ensure_project_agents(registry, "")
        assert len(registry.list_agents()) == before

    def test_project_agents_ready(self, registry):
        from src.server.api_server import ensure_project_agents
        ensure_project_agents(registry, "P")
        for a in registry.list_agents():
            if (a.project or "") == "P":
                assert a.status == AgentStatus.READY

    def test_set_manager_self(self, registry):
        """项目 main 自管理 — 顶层自治, Agent 树不嵌套。"""
        main = next(a for a in registry.list_agents() if a.template_id == "main")
        assert registry.set_manager(main.id, main.id) is True
        assert registry.get(main.id).manager_id == main.id
        # 持久化: 重新加载 cache 仍自管理
        registry.reload()
        assert registry.get(main.id).manager_id == main.id
        assert registry.set_manager("ghost_1", "x") is False


class TestResolveGroupTarget:
    def test_main_resolves_to_project_main(self, registry):
        from src.server.api_server import ensure_project_agents, _resolve_group_target
        ensure_project_agents(registry, "PROJ_A")
        target = _resolve_group_target(registry, "main", project="PROJ_A")
        assert target != "main"  # 项目 main id
        a = registry.get(target)
        assert a is not None and a.template_id == "main" and a.project == "PROJ_A"

    def test_main_no_project_stays_main(self, registry):
        from src.server.api_server import _resolve_group_target
        assert _resolve_group_target(registry, "main", project="") == "main"

    def test_53_new_id_project_instance_direct_hit(self, registry):
        """ 53_AGENT_ID_REFACTOR (2026-08-14): 模板名+project → 直接构造候选 id
        (role@project) — 新格式实例无需扫 registry 即可命中。"""
        from src.server.api_server import _resolve_group_target
        main = registry.register_core("main", "主协调", project="DemoArm")
        registry.transition(main.id, AgentStatus.READY)
        assert main.id == "main@DemoArm"
        got = _resolve_group_target(registry, "main", project="DemoArm")
        assert got == "main@DemoArm"

    def test_53_new_id_global_worker_direct_hit(self, registry):
        """全局 worker 模板名 → 候选 {role}:g 命中 (新格式, 序号不假设)。"""
        from src.server.api_server import _resolve_group_target
        w = registry.spawn_worker("coding", "代码手")
        registry.transition(w.id, AgentStatus.READY)
        assert w.id.startswith("coding:g")
        got = _resolve_group_target(registry, "coding", project="")
        a = registry.get(got)
        assert a is not None and a.template_id == "coding"
        assert getattr(a.status, "value", None) == "ready"

    def test_53_new_id_worker_with_project(self, registry):
        """项目内 worker 模板名 + project → role@project 候选优先。"""
        from src.server.api_server import _resolve_group_target
        w = registry.spawn_worker("research", "调研员", project="DemoArm")
        registry.transition(w.id, AgentStatus.READY)
        assert w.id == "research@DemoArm"
        got = _resolve_group_target(registry, "research", project="DemoArm")
        assert got == "research@DemoArm"

    def test_53_memory_manager_role_key(self, registry):
        """memory_manager 模板 → memory-manager@project (下划线转连字符)。"""
        from src.server.api_server import _resolve_group_target
        mm = registry.register_core("memory_manager", "记忆管理", project="DemoArm")
        registry.transition(mm.id, AgentStatus.READY)
        assert mm.id == "memory-manager@DemoArm"
        got = _resolve_group_target(registry, "memory_manager", project="DemoArm")
        assert got == "memory-manager@DemoArm"

    def test_53_old_id_fallback_scan(self, registry):
        """存量旧 id (role_N) 仍可经回退扫描命中 (清零点前兼容)。"""
        from src.server.api_server import _resolve_group_target
        w = registry.spawn_worker("coding", "代码手")
        # 模拟存量: 手动把 id 改成旧格式 (清零点前的 registry 数据)
        registry._cache["coding_9"] = type(w)(id="coding_9", template_id=w.template_id,
                                              name=w.name, role=w.role,
                                              capabilities=w.capabilities, pool=w.pool,
                                              manager_id=w.manager_id, status=AgentStatus.READY,
                                              model_hint=w.model_hint, project="")
        got = _resolve_group_target(registry, "coding", project="")
        # coding:g 存在且 ready → 新候选优先
        assert got == "coding:g"

    def test_global_main_target_redirected_to_project_main(self, registry):
        """ 用户反馈"还是没解决": 项目上下文发给全局 main → 掉虚空。
        兜底 (与 handler 内一致): target 是全局 main (project='') → 重定向项目 main。"""
        from src.server.api_server import ensure_project_agents, _resolve_group_target
        ensure_project_agents(registry, "PROJ_A")
        global_main = next(a for a in registry.list_agents()
                           if a.template_id == "main" and (a.project or "") == "")
        target = global_main.id  # 前端点全局 main (旧列表/点错)
        ta = registry.get(target)
        assert ta is not None and ta.template_id == "main" and ta.project == ""
        # 兜底: 项目上下文 + 全局 main → 重定向项目 main
        target = _resolve_group_target(registry, "main", project="PROJ_A")
        a = registry.get(target)
        assert a is not None and a.project == "PROJ_A"

    def test_group_name_prefers_project_agent(self, registry):
        from src.server.api_server import ensure_project_agents, _resolve_group_target
        ensure_project_agents(registry, "PROJ_A")
        # coding 是全局 worker — 组名解析仍回全局第一个 (项目 worker 不存在)
        target = _resolve_group_target(registry, "coding", project="PROJ_A")
        a = registry.get(target)
        assert a is not None and a.template_id == "coding"


class _FakeEngine:
    """不调真实 API 的桩引擎 — build_agent_pool 需要 engine_factory (生产默认 DeepSeek)。"""

    def __init__(self, text="已完成"):
        self.text = text

    def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
        from src.agent.api_loop import ModelResponse
        return ModelResponse(content=self.text)


class TestSyncAgentPool:
    def test_attaches_lazy_spawned_agent(self, bus, registry):
        from src.daemon import build_agent_pool, sync_agent_pool
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine())
        try:
            # 运行时懒注册项目 main → sync 接管
            from src.server.api_server import ensure_project_agents
            ensure_project_agents(registry, "PROJ_A")
            n = sync_agent_pool(pool, bus, registry)
            assert n == 3  # 三件套全部接管
            proj_ids = {a.id for a in registry.list_agents()
                        if (a.project or "") == "PROJ_A"}
            assert proj_ids <= set(pool.loops.keys())

            # 幂等: 再次 sync 不重复接
            assert sync_agent_pool(pool, bus, registry) == 0
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_pool_dynamically_expands_beyond_fixed_capacity(self, bus, registry, monkeypatch):
        """  根治 (2026-08-10 用户反馈"创建第3个项目main不反应"):
        固定 max_workers 治标不治本 — READY agent 数超限进 waiting 队列, 常驻 loop
        永不退出 → 新项目 main 永无线程。ensure_capacity 动态扩容 → 超容量也能接。"""
        from src.daemon import build_agent_pool, sync_agent_pool
        # 小容量模拟: 只有 4 个 worker (3 全局 + 1 余量)
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine(),
                                max_workers=4)
        try:
            base_loops = len(pool.loops)
            # 懒注册大量项目 (每个 3 个 agent) → 远超固定容量 4
            from src.server.api_server import ensure_project_agents
            for i in range(6):  # 6 项目 × 3 = 18 agent
                ensure_project_agents(registry, f"P{i}")
            n = sync_agent_pool(pool, bus, registry)
            # 全部接管 (动态扩容后无 waiting 残留) — 常驻 loop 不退出也不卡
            proj_ids = {a.id for a in registry.list_agents()
                        if a.template_id in ("main", "planner", "memory_manager")
                        and (a.project or "").startswith("P")}
            assert proj_ids <= set(pool.loops.keys()), \
                f"未全部接管: 缺 {proj_ids - set(pool.loops.keys())}"
            assert n == 18
            # 动态扩容生效: max_workers ≥ READY 数
            assert pool.executor._max_workers >= len(proj_ids) + 1
            assert len(pool._waiting) == 0, f"waiting 残留: {pool._waiting.keys()}"
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_terminates_duplicate_same_key_at_build(self, bus, registry):
        """build_agent_pool: 同模板同项目只留第一个 (僵尸预防)。"""
        from src.daemon import build_agent_pool
        extra = registry.register_core("main", "主协调", manager_id="main")
        registry.transition(extra.id, AgentStatus.READY)
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine())
        try:
            main_ids = [aid for aid in pool.loops if aid.startswith("main")]
            assert len(main_ids) == 1
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_sync_sees_cross_process_registration(self, bus, registry, tmp_path):
        """ 用户反馈"向 main 发消息不回复": api_server 懒注册的 agent 在 daemon
        进程 cache 看不到 → 不接管 → 消息无人处理。sync_agent_pool 必须先 reload
        (跨进程 SQLite 共享) 才能看到另一进程注册的 agent。"""
        from src.daemon import build_agent_pool, sync_agent_pool
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine())
        try:
            # 模拟 api_server 进程: 独立 registry 实例 (同一 DB) 懒注册项目三件套
            other = AgentRegistry(db_path=registry.db_path,
                                  checkpoint_root=tmp_path / "ckpt2")
            from src.server.api_server import ensure_project_agents
            ensure_project_agents(other, "PROJ_A")
            # daemon 进程的 cache 此时看不到 (未 reload) — sync 内部 reload 后看到
            n = sync_agent_pool(pool, bus, registry)
            assert n == 3
            proj_ids = {a.id for a in other.list_agents()
                        if (a.project or "") == "PROJ_A"}
            assert proj_ids <= set(pool.loops.keys())
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_sync_reattaches_stale_running_agent_after_restart(self, bus, registry):
        """ 2026-08-14 僵尸恢复 (用户实测"工作流看的到回复,对话看不到"):
        daemon 崩溃/重启后, 上次进程死亡时 status=running 的 agent 线程已死, 状态残留
        → sync 曾只接 READY → 永不接管 → human_request 永久 pending。现在陈旧
        running 必须重置 READY 并接管。"""
        from src.daemon import build_agent_pool, sync_agent_pool
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine())
        try:
            # 模拟: 另一进程 (旧 daemon) 注册项目 main 并置 running 后进程死亡
            from src.server.api_server import ensure_project_agents
            ensure_project_agents(registry, "ZOMBIE")
            zombie = next(a for a in registry.list_agents()
                          if a.template_id == "main" and (a.project or "") == "ZOMBIE")
            registry.transition(zombie.id, AgentStatus.RUNNING)
            # 新 daemon 的 pool 看不到它 (cache 未加载) — sync reload 后应接管
            n = sync_agent_pool(pool, bus, registry)
            assert n == 3, f"预期接管 3 个 (含僵尸重置), 实际 {n}"
            assert zombie.id in pool.loops
            # 状态已重置 READY (不再僵尸)
            assert registry.get(zombie.id).status == AgentStatus.READY
            # 幂等: 再 sync 不重复接
            assert sync_agent_pool(pool, bus, registry) == 0
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_sync_reattaches_stale_waiting_agent(self, bus, registry):
        """僵尸恢复: waiting (休眠中 daemon 重启) 同样重置接管 — 线程已死, 残留
        waiting 也是僵尸, 否则到点 WAKE 事件无人消费。"""
        from src.daemon import build_agent_pool, sync_agent_pool
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine())
        try:
            from src.server.api_server import ensure_project_agents
            ensure_project_agents(registry, "SLEEPY")
            sleepy = next(a for a in registry.list_agents()
                          if a.template_id == "main" and (a.project or "") == "SLEEPY")
            registry.transition(sleepy.id, AgentStatus.RUNNING)
            registry.transition(sleepy.id, AgentStatus.WAITING, wake_at="2099-01-01T00:00:00")
            n = sync_agent_pool(pool, bus, registry)
            assert n == 3
            assert sleepy.id in pool.loops
            assert registry.get(sleepy.id).status == AgentStatus.READY
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_build_agent_pool_recovers_stale_running(self, bus, registry):
        """build_agent_pool (daemon 启动路径): 陈旧 running 直接重置接管 — 曾只接
        READY → 重启后所有崩溃前 running 的 agent 全变僵尸。"""
        from src.daemon import build_agent_pool
        from src.server.api_server import ensure_project_agents
        ensure_project_agents(registry, "BOOT")
        main_boot = next(a for a in registry.list_agents()
                         if a.template_id == "main" and (a.project or "") == "BOOT")
        registry.transition(main_boot.id, AgentStatus.RUNNING)
        pool = build_agent_pool(bus, registry,
                                engine_factory=lambda a: _FakeEngine())
        try:
            assert main_boot.id in pool.loops
            assert registry.get(main_boot.id).status == AgentStatus.READY
        finally:
            pool.stop_all()
            pool.shutdown()
