"""
N2 System Event Bus 升级测试 — 两层类型系统持久化 + publish_standard + 跨 Group 校验。


  - protocol_type/reply_to 列持久化 (round-trip)
  - publish_standard 接受 StandardEvent (域事件 + 无域事件 human_request)
  - 跨 Group 控制校验兜底 (target 是 Worker 且 source ≠ manager → 拒绝; = manager → 放行)
  - 向后兼容: 旧域事件发布/消费不受影响
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import Event, make_event
from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.interaction.protocol import EventType, StandardEvent, to_bus_event


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")
    return reg


@pytest.fixture
def resolver_registry(tmp_path: Path) -> AgentRegistry:
    """带 worker 的 registry (coding_1 mgr=main) — 供跨 Group 校验。"""
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")
    coding = reg.spawn_worker("coding", "代码手", manager_id="main")
    reg.transition(coding.id, AgentStatus.READY)
    return reg


def _bus(tmp_path: Path, resolver=None) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db", agent_resolver=resolver)


class TestTwoLayerPersistence:
    def test_protocol_type_roundtrip(self, tmp_path: Path):
        bus = _bus(tmp_path)
        se = StandardEvent(
            source="main", target="coding", type=EventType.agent_delegate, priority=2,
            payload={"event_type": "TASK_CREATED", "task_id": "t-1", "title": "改代码"})
        evt = bus.publish_standard(se)
        assert evt.type == "TASK_CREATED"
        assert evt.protocol_type == "agent_delegate"
        # round-trip: 从库读回, 两层字段都在 (target="coding" → coding 消费者可见)
        evts = bus.peek("coding", limit=10)
        assert evts[0].type == "TASK_CREATED"
        assert evts[0].protocol_type == "agent_delegate"

    def test_reply_to_roundtrip(self, tmp_path: Path):
        bus = _bus(tmp_path)
        se = StandardEvent(
            source="coding", target="main", type=EventType.agent_report, priority=2,
            payload={"event_type": "TASK_PHASE_COMPLETE", "task_id": "t-1",
                     "agent": "coding", "phase": "task", "summary": "完成"},
            reply_to="evt_0001")
        evt = bus.publish_standard(se)
        evts = bus.peek("main", limit=10)
        assert evts[0].reply_to == "evt_0001"

    def test_human_request_no_domain_type(self, tmp_path: Path):
        """human_request 无域事件 → type=协议类型本身, 跳过域注册表校验。"""
        bus = _bus(tmp_path)
        se = StandardEvent(source="human", target="main",
                           type=EventType.human_request, priority=3,
                           payload={"content": "你好"})
        evt = bus.publish_standard(se)
        assert evt.type == "human_request"
        evts = bus.peek("main", limit=10)
        assert evts[0].type == "human_request"
        # 可被 from_bus_event 还原
        from src.interaction.protocol import from_bus_event
        se2 = from_bus_event(evts[0])
        assert se2.type == EventType.human_request

    def test_legacy_domain_event_backward_compat(self, tmp_path: Path):
        """旧 make_event → publish 路径不受影响 (无 protocol_type/reply_to 也正常)。"""
        bus = _bus(tmp_path)
        evt = bus.publish(make_event(
            "MEMORY_SUMMARY", source="coding_1", priority=3,
            payload={"summary": "x"}))
        assert evt.id
        evts = bus.peek("memory_manager", capabilities={"memory"}, limit=10)
        assert evts[0].type == "MEMORY_SUMMARY"
        assert evts[0].protocol_type is None  # 旧事件无协议层

    def test_envelope_contains_two_layer(self, tmp_path: Path):
        bus = _bus(tmp_path)
        se = StandardEvent(source="main", target="planner",
                           type=EventType.agent_delegate, priority=2,
                           payload={"event_type": "COLLAB_STARTED", "collab_id": "c_1",
                                    "goal": "调研", "project": "demolab"})
        evt = bus.publish_standard(se)
        env = evt.to_envelope()
        assert env["protocol_type"] == "agent_delegate"
        assert env["type"] == "COLLAB_STARTED"


class TestCrossGroupValidation:
    def test_control_to_unowned_worker_rejected(self, tmp_path: Path, resolver_registry):
        reg = resolver_registry
        coding = [a for a in reg.list_agents() if a.template_id == "coding"][0]
        bus = _bus(tmp_path, resolver=reg.get)
        # 外部 agent 直接指挥 coding_1 (未持有) → 拒绝
        se = StandardEvent(
            source="research_1", target=coding.id, type=EventType.agent_delegate, priority=3,
            payload={"event_type": "TASK_CREATED", "task_id": "t-x", "title": "改代码"})
        with pytest.raises(Exception, match="跨 Group"):
            bus.publish_standard(se)

    def test_control_to_owned_worker_allowed(self, tmp_path: Path, resolver_registry):
        reg = resolver_registry
        coding = [a for a in reg.list_agents() if a.template_id == "coding"][0]
        bus = _bus(tmp_path, resolver=reg.get)
        # 直接 manager (main) 指挥自己 worker → 放行
        se = StandardEvent(
            source="main", target=coding.id, type=EventType.agent_delegate, priority=3,
            payload={"event_type": "TASK_CREATED", "task_id": "t-y", "title": "改代码"})
        evt = bus.publish_standard(se)
        assert evt.id

    def test_info_event_to_worker_unrestricted(self, tmp_path: Path, resolver_registry):
        """信息事件 (report) 不限制 target — 读全透明。"""
        reg = resolver_registry
        coding = [a for a in reg.list_agents() if a.template_id == "coding"][0]
        bus = _bus(tmp_path, resolver=reg.get)
        se = StandardEvent(
            source="research_1", target=coding.id, type=EventType.agent_report, priority=2,
            payload={"event_type": "TASK_PHASE_COMPLETE", "task_id": "t-1",
                     "agent": "research_1", "phase": "task", "summary": "汇报"})
        evt = bus.publish_standard(se)  # 不拒绝
        assert evt.id

    def test_no_resolver_skips_check(self, tmp_path: Path, registry):
        """未配置 agent_resolver → 不拦截 (老部署兼容)。"""
        bus = _bus(tmp_path)
        se = StandardEvent(
            source="research_1", target="coding_1", type=EventType.agent_delegate, priority=3,
            payload={"event_type": "TASK_CREATED", "task_id": "t-1", "title": "x"})
        evt = bus.publish_standard(se)
        assert evt.id
