"""


覆盖:
  AgentThreadPool    — submit/monitor (崩溃重启)/stop_all
  build_agent_loop   — 接线 coding Agent (Group Bus + InteractionLoop + AgentLoop)
  EventBusDaemon 集成 — agent_pool 随 daemon 运行 + monitor
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from src.daemon import AgentThreadPool, build_agent_loop, EventBusDaemon
from src.events.sqlite_bus import SQLiteEventBus
from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.agent.runtime import AgentRuntime
from src.interaction.frontend import EventStreamHub
from src.interaction.protocol import EventType, StandardEvent
from src.model_adapter.base import ModelResponse


class FakeEngine:
    """返回固定最终文本 — 单轮完成。"""

    def __init__(self, text="coding 收到"):
        self.text = text

    def complete(self, messages, tools=None, on_chunk=None, on_reasoning=None):
        return ModelResponse(content=self.text)


class CrashLoop:
    """模拟崩溃的 Agent 主循环 (run 抛异常)。"""

    def __init__(self):
        self._agent_id = "crash_loop"
        self.stop_event = threading.Event()

    def run(self):
        raise RuntimeError("boom")


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")
    coding = reg.spawn_worker("coding", "代码手", manager_id="main")
    reg.transition(coding.id, AgentStatus.READY)
    return reg


def _coding(registry):
    return [a for a in registry.list_agents() if a.template_id == "coding"][0]


class TestAgentThreadPool:
    def test_submit_and_run_agent_loop(self, bus, registry):
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        coding = _coding(registry)
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine())
        pool = AgentThreadPool(max_workers=2)
        try:
            pool.submit(loop)
            # 发一条定向 coding 的消息
            bus.publish_standard(StandardEvent(
                source="human", target=coding.id, type=EventType.human_request,
                priority=3, payload={"content": "帮我改代码"}))
            # 等线程池处理
            deadline = time.time() + 5
            while time.time() < deadline and not received:
                time.sleep(0.05)
                pool.monitor()
            assert received, "agent 主循环未在超时内处理输入"

            assert len(received) == 1
            assert received[0].payload["content"] == "coding 收到"
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_main_kill_agent_stops_worker_loop(self, bus, registry):
        """C14 端到端真杀: main 调 kill_agent → worker TERMINATED → daemon reap 停 loop。

        前半段 (工具置状态 + 发 killed 事件) 在 test_permissions_cross_group::TestKillAgent 单测;
        本测试覆盖后半段: AgentLoop 的 stop_event 被 daemon._reap_terminated 置位,
        worker 主循环真正退出 (不再 drain/推理/回复)。
        """
        from src.interaction.executor import InteractionExecutor
        from src.agent.permissions import PermissionMatrix

        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        coding = _coding(registry)
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine())
        pool = AgentThreadPool(max_workers=2)
        try:
            pool.submit(loop)
            # 等 loop 起跑
            deadline = time.time() + 3
            while time.time() < deadline and coding.id not in pool.loops:
                time.sleep(0.02)
            assert coding.id in pool.loops, "worker loop 未提交"

            # main 调 kill_agent (executor 协作工具)
            main = registry.get("main")
            ex = InteractionExecutor(bus=bus, registry=registry,
                                     permissions=PermissionMatrix())
            r = ex.execute(
                {"id": "c", "name": "kill_agent",
                 "arguments": {"agent_id": coding.id}},
                main)
            assert r.success, r.error
            assert registry.get(coding.id).status == AgentStatus.TERMINATED
            # killed 协作标记已入 bus (依赖断裂)
            _killed = [e for e in bus.list_events(limit=100)
                       if getattr(e, "type", "") == "TASK_PHASE_COMPLETE"
                       and (e.payload or {}).get("reason") == "killed"]
            assert _killed, "无 TASK_PHASE_COMPLETE(killed) 协作标记"

            # 模拟 daemon._reap_terminated: preempt + stop_agent (H1/P2 真杀)
            pool.preempt(coding.id)
            stopped = pool.stop_agent(coding.id)
            assert stopped, "worker loop 未找到"
            # 等 loop 主循环退出 (future done)
            deadline = time.time() + 3
            while time.time() < deadline:
                _, fut = pool.loops[coding.id]
                if fut.done():
                    break
                time.sleep(0.02)
            assert loop.stop_event.is_set(), "worker 主循环 stop_event 未置位 (真杀失败)"

            # 再发消息 → worker 已被杀, 不应再回复
            bus.publish_standard(StandardEvent(
                source="human", target=coding.id, type=EventType.human_request,
                priority=3, payload={"content": "还在吗"}))
            time.sleep(0.3)
            assert len(received) == 0, f"worker 被杀后仍在回复: {len(received)}"
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_monitor_restarts_crashed_loop(self):
        pool = AgentThreadPool(max_workers=2)
        try:
            pool.submit(CrashLoop())
            # 等 future 完成 (崩溃)
            deadline = time.time() + 3
            while time.time() < deadline:
                _, fut = pool.loops["crash_loop"]
                if fut.done():
                    break
                time.sleep(0.02)
            assert pool.loops["crash_loop"][1].done()
            # H2: monitor → 退避延迟重启 (crash 计数 + 退避后自动重提交)
            pool.monitor()
            assert pool._crash_count.get("crash_loop", 0) >= 1, "崩溃应被计数"
            # 退避后 loop 会被重新 submit — 等退避完成
            deadline = time.time() + 3
            restarted = False
            while time.time() < deadline:
                if "crash_loop" in pool.loops:
                    _, new_fut = pool.loops["crash_loop"]
                    if new_fut is not fut:
                        restarted = True
                        break
                time.sleep(0.05)
            assert restarted, "退避后 loop 应被重新 submit"
        finally:
            pool.stop_all()
            pool.shutdown()

    def test_stop_all_sets_stop_event(self, bus, registry):
        frontend = EventStreamHub()
        coding = _coding(registry)
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine())
        pool = AgentThreadPool(max_workers=2)
        try:
            pool.submit(loop)
            pool.stop_all()
            assert loop.stop_event.is_set()
        finally:
            pool.shutdown()


class TestN17Scheduling:
    """N17 (01  + 决策18): 优先级排队 + 负载均衡 + 抢占。

    用 mock executor（不启真实线程）验证队列结构逻辑 — 避免 teardown 等长驻线程。
    """

    def _pool_with_mock_executor(self, max_workers: int):
        """AgentThreadPool + mock executor (submit 立即返回假 future, 不跑 run)。"""
        import unittest.mock as mock
        pool = AgentThreadPool(max_workers=max_workers)
        real_submit = pool.executor.submit

        def fake_submit(fn, *a, **k):
            fut = mock.Mock()
            fut.done.return_value = False
            return fut

        pool.executor = mock.Mock()
        pool.executor._max_workers = max_workers
        pool.executor.submit.side_effect = fake_submit
        return pool

    def test_waiting_queued_when_pool_full(self):
        """负载均衡: 池满 → 多余 loop 排队 (不丢, 不进 loops)。"""
        pool = self._pool_with_mock_executor(max_workers=1)
        l1 = SimpleLoop("a")
        pool.submit(l1)
        assert "a" in pool.loops
        # 池满 → 第二个排队 (不进 loops)
        l2 = SimpleLoop("b")
        pool.submit(l2)
        assert "b" in pool._waiting
        assert "b" not in pool.loops
        # 幂等: 重复 submit 排队中 agent 不重复入队
        pool.submit(l2)
        assert pool._waiting["b"] == (l2, 0)
        pool.shutdown()

    def test_high_priority_queued_first(self):
        """优先级排队: 池满时多 agent 入队, 等待队列按 priority 排序。"""
        pool = self._pool_with_mock_executor(max_workers=1)
        pool.submit(SimpleLoop("a"))
        pool.submit(SimpleLoop("low"), priority=1)
        pool.submit(SimpleLoop("high"), priority=5)
        assert pool._waiting["low"][1] == 1
        assert pool._waiting["high"][1] == 5
        pool.shutdown()

    def test_fill_from_waiting_priority_order(self):
        """负载均衡: 空闲时从等待队列按 priority 降序补位 (先 high 后 low)。"""
        pool = self._pool_with_mock_executor(max_workers=1)
        pool.submit(SimpleLoop("a"))
        pool.submit(SimpleLoop("low"), priority=1)
        pool.submit(SimpleLoop("high"), priority=5)
        assert set(pool._waiting) == {"low", "high"}
        # 模拟 a 停止 (释放唯一槽) → monitor 补位: 先 high (priority 最高)
        pool.loops.pop("a")
        pool.monitor()
        assert "high" in pool.loops       # 高优先先补
        assert "low" in pool._waiting      # 池满 (high) → low 排队
        pool.shutdown()

    def test_monitor_removes_stopped_loop(self):
        """负载均衡: 正常停止 (stop_event set) 的 loop 从活跃集移除 (释放配额)。"""
        import unittest.mock as mock
        pool = self._pool_with_mock_executor(max_workers=2)
        a = SimpleLoop("a")
        pool.submit(a)
        # future done + stop_event set → monitor 移除
        pool.loops["a"] = (a, mock.Mock())
        pool.loops["a"][1].done.return_value = True
        a.stop_event.set()
        pool.monitor()
        assert "a" not in pool.loops
        pool.shutdown()

    def test_preempt_sets_stop_signal(self, bus, registry):
        """抢占: pool.preempt(agent_id) → 中断该 agent 当前推理。"""
        import unittest.mock as mock
        pool = self._pool_with_mock_executor(max_workers=2)
        loop = mock.Mock()
        loop._agent_id = "coding_9"
        pool.submit(loop)
        pool.preempt("coding_9")
        loop.preempt.assert_called_once()
        pool.shutdown()


class SimpleLoop:
    """最小 loop 桩 (仅持有 stop_event/_agent_id, 不跑线程 — N17 测试用 mock executor)。"""

    def __init__(self, agent_id: str, sleep_s: float = 0.0):
        self._agent_id = agent_id
        self._sleep_s = sleep_s
        self.stop_event = threading.Event()

    def run(self):
        return 0


class TestDaemonIntegration:
    def test_daemon_drives_system_bus_and_agent_pool(self, bus, registry):
        """EventBusDaemon + agent_pool 同时运转 (scheduler + agent 线程)。"""
        frontend = EventStreamHub()
        received = []
        frontend.subscribe(received.append)
        coding = _coding(registry)
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine(text="分析中"))
        pool = AgentThreadPool(max_workers=2)
        pool.submit(loop)
        # daemon: scheduler (无 pipeline) + agent pool
        runtime = AgentRuntime(bus, registry)
        daemon = EventBusDaemon(runtime, pipelines=[], agent_pool=pool,
                                poll_interval=0.05)
        try:
            # 后台线程跑 daemon
            t = threading.Thread(target=lambda: daemon.run_until(1.5), daemon=True)
            t.start()
            # 发消息给 coding
            bus.publish_standard(StandardEvent(
                source="human", target=coding.id, type=EventType.human_request,
                priority=3, payload={"content": "跑一下仿真"}))
            deadline = time.time() + 5
            while time.time() < deadline and not received:
                time.sleep(0.05)
            assert received, "daemon + agent_pool 未联动处理输入"
            assert len(received) == 1  # N13: 回复只推一次
            assert "分析中" in received[0].payload["content"]
        finally:
            daemon.stop()
            pool.shutdown()


class TestEnsureCoreAgentsSkipsTerminated:
    """B1/B2 (2026-08-06): 死 agent 不挡幂等引导 — terminated 的同模板 agent 应被
    _find_agent 跳过, ensure_core_agents 新建 READY manager 供 build_agent_pool 接线。"""

    def test_find_agent_skips_terminated(self, tmp_path):
        from src.daemon import _find_agent
        reg = AgentRegistry(db_path=tmp_path / "agents.db", checkpoint_root=tmp_path / "ckpt")
        dead = reg.spawn_worker("research", "调研员", manager_id="main")
        reg.transition(dead.id, AgentStatus.TERMINATED)
        # terminated 被跳过 → 找不到 → None (引导会新建)
        assert _find_agent(reg, "research", "调研员") is None

    def test_ensure_core_agents_respawns_when_previous_terminated(self, tmp_path):
        from src.daemon import ensure_core_agents, _find_agent
        reg = AgentRegistry(db_path=tmp_path / "agents.db", checkpoint_root=tmp_path / "ckpt")
        dead = reg.spawn_worker("research", "调研员", manager_id="main")
        reg.transition(dead.id, AgentStatus.TERMINATED)
        ensure_core_agents(reg)
        fresh = _find_agent(reg, "research", "调研员")
        assert fresh is not None
        # P2 (2026-08-15): 修复语义 — terminated 的规范全局实例先删除再重建,
        # 新实例拿回规范 id research:g (曾生成 research:g2 孤儿, 委派寻址歧义)。
        # 校验点: 旧记录已被清除, 新记录是 READY 的独立实例 (created_time 不同)。
        assert fresh.status == AgentStatus.READY
        assert reg.get("research:g") is fresh
        assert reg.get("research:g2") is None  # 不再生成 g2 孤儿
        researchs = [a for a in reg.list_agents() if a.template_id == "research"]
        assert len(researchs) == 1 and researchs[0].id == "research:g"
