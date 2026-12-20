"""


覆盖:
  GroupBus (StandardBus)    — drain/peek/ack + 优先级重排 + target 定向输入流
  FullGroupBus (Main Group) — 去重 + 反压
  build_group_bus 工厂      — 按 group_id 解析 Manager
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.events.group_bus import FullGroupBus, GroupBus, build_group_bus
from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.interaction.protocol import EventType, StandardEvent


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


def _human_request(target: str, content: str, priority: int = 3) -> StandardEvent:
    return StandardEvent(source="human", target=target,
                         type=EventType.human_request, priority=priority,
                         payload={"content": content})


class TestGroupBus:
    def test_drain_target_direct_input_stream(self, bus, registry):
        gb = GroupBus(bus, "main", "main")
        # 人消息定向 main
        bus.publish_standard(_human_request("main", "优化抓取策略"))
        stream = gb.drain()
        assert len(stream) == 1
        se = stream[0]
        assert se.type == EventType.human_request
        assert se.payload["content"] == "优化抓取策略"

    def test_drain_only_own_group(self, bus, registry):
        """coding group 只收到定向自己的事件, 不收 main 的。"""
        coding_mgr = [a for a in registry.list_agents() if a.template_id == "coding"][0]
        gb_main = GroupBus(bus, "main", "main")
        gb_coding = GroupBus(bus, "coding", coding_mgr.id)
        bus.publish_standard(_human_request("main", "给 main 的"))
        assert len(gb_coding.drain()) == 0  # coding 收不到 main 的定向事件
        assert len(gb_main.drain()) == 1

    def test_priority_reorder(self, bus, registry):
        gb = GroupBus(bus, "main", "main")
        bus.publish_standard(_human_request("main", "低优先级", priority=1))
        bus.publish_standard(_human_request("main", "高优先级", priority=5))
        stream = gb.drain(limit=10)
        # 高优先级先处理
        assert stream[0].priority == 5
        assert stream[0].payload["content"] == "高优先级"

    def test_ack_advances_cursor(self, bus, registry):
        gb = GroupBus(bus, "main", "main")
        bus.publish_standard(_human_request("main", "第一次"))
        stream = gb.drain()
        assert len(stream) == 1
        gb.ack(stream[0].id)  # 处理完成
        assert len(gb.drain()) == 0  # 不再重投

    def test_unacked_redelivered_at_least_once(self, bus, registry):
        """未 ack → 重投 (at-least-once)。"""
        gb = GroupBus(bus, "main", "main")
        bus.publish_standard(_human_request("main", "未处理"))
        assert len(gb.drain()) == 1
        assert len(gb.drain()) == 1  # 未 ack → 再次可见


class TestFullGroupBus:
    def test_human_request_never_deduped(self, bus, registry):
        """ 2026-08-14 吞消息修复 (用户实测"连发两条'你好'只回一条"):
        human_request (用户主动消息) 绝不去重 — 连发两条相同内容是合法输入, 每条都要
        回复。曾 60s 窗口去重 → 第二条被静默 ack → done 无回复。"""
        fb = FullGroupBus(bus, "main", "main")
        bus.publish_standard(_human_request("main", "你好"))
        bus.publish_standard(_human_request("main", "你好"))  # 相同指纹
        stream = fb.drain(limit=10)
        assert len(stream) == 2  # 不去重: 两条都返回
        assert [s.payload["content"] for s in stream] == ["你好", "你好"]

    def test_agent_auto_event_still_deduped(self, bus, registry):
        """去重仍对 agent/系统自动事件生效 (防重复广播撕裂上下文) — 只豁免用户消息。"""
        fb = FullGroupBus(bus, "main", "main")
        for _ in range(2):
            bus.publish_standard(StandardEvent(
                source="coding_1", target=None, type=EventType.system_event,
                payload={"event_type": "TASK_CREATED", "task_id": "t1", "title": "重复任务"}))
        stream = fb.drain(limit=10)
        assert len(stream) == 1  # agent 自动广播仍去重

    def test_different_content_not_deduped(self, bus, registry):
        fb = FullGroupBus(bus, "main", "main")
        bus.publish_standard(_human_request("main", "内容A"))
        bus.publish_standard(_human_request("main", "内容B"))
        stream = fb.drain(limit=10)
        assert len(stream) == 2

    def test_backpressure_shrinks_limit(self, bus, registry, monkeypatch):
        fb = FullGroupBus(bus, "main", "main")
        monkeypatch.setattr(fb, "_pending_target_count", lambda: 60)  # 严重堆积
        # 灌 6 个事件
        for i in range(6):
            bus.publish_standard(_human_request("main", f"内容{i}"))
        # 反压生效: 单批 drain 上限被压缩
        stream = fb.drain(limit=10)
        assert len(stream) < 6  # 批次被反压压缩

    def test_inherits_priority_and_ack(self, bus, registry):
        fb = FullGroupBus(bus, "main", "main")
        bus.publish_standard(_human_request("main", "高", priority=5))
        bus.publish_standard(_human_request("main", "低", priority=1))
        stream = fb.drain(limit=10)
        assert stream[0].priority == 5
        fb.ack_all(stream)
        assert len(fb.drain()) == 0


class TestFactory:
    def test_build_group_bus_resolves_manager(self, bus, registry):
        gb = build_group_bus(bus, registry, "main")
        assert gb.manager_id == "main"
        assert isinstance(gb, GroupBus)  # 默认 StandardBus

    def test_build_full_bus_for_main(self, bus, registry):
        fb = build_group_bus(bus, registry, "main", full=True)
        assert isinstance(fb, FullGroupBus)

    def test_build_without_registry_falls_back_group_id(self, bus):
        gb = build_group_bus(bus, None, "main")
        assert gb.manager_id == "main"
