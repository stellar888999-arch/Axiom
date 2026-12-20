
#
# 覆盖:
#   1. 注册表: 13 个事件类型齐全 + 信封校验（未知类型/缺字段/优先级/payload schema）
#   2. SQLiteEventBus: publish → consume → ack 往返、游标推进、路由（target/capability/广播）
#   3. wake_at 定时可见
#   4. at-least-once: 未 ack 的事件重投；ack(failed) 永久跳过留审计


import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.events.sqlite_bus import SQLiteEventBus, _parse_seq, _public_id
from src.events.types import (
    EVENT_REGISTRY,
    Event,
    EventType,
    EventValidationError,
    make_event,
    validate_event,
)
from src.interaction.protocol import StandardEvent


def _bus(tmp_path):
    return SQLiteEventBus(tmp_path / "eb.db")


# ═══════════════════════════════════════════════════════
# 1. 注册表 + 信封校验
# ═══════════════════════════════════════════════════════

def test_registry_has_all_13_event_types():
    expected = {t.value for t in EventType}
    assert set(EVENT_REGISTRY.keys()) == expected
    # 13 基础 + 6 协作/升级 + 1 poison = 20
    assert len(EVENT_REGISTRY) == 20


def test_make_event_default_priority_from_registry():
    evt = make_event("MEMORY_SUMMARY", "coding_agent",
                     {"summary": "x"})
    assert evt.priority == EVENT_REGISTRY["MEMORY_SUMMARY"]["priority"] == 3


def test_unknown_type_rejected():
    with pytest.raises(EventValidationError):
        make_event("NOT_A_TYPE", "agent", {})


def test_missing_source_rejected():
    evt = Event(type="MEMORY_SUMMARY", payload={"summary": "x"})
    with pytest.raises(EventValidationError):
        validate_event(evt)


def test_bad_priority_rejected():
    with pytest.raises(EventValidationError):
        make_event("MEMORY_SUMMARY", "agent", {"summary": "x"},
                   priority=9)


def test_missing_required_payload_field_rejected():

    with pytest.raises(EventValidationError):
        make_event("MEMORY_SUMMARY", "agent", {"trigger": "manual"})


def test_unknown_payload_field_rejected():
    with pytest.raises(EventValidationError):
        make_event("MEMORY_SUMMARY", "agent",
                   {"summary": "x", "typo_field": 1})


def test_sleep_requires_wake_at():
    with pytest.raises(EventValidationError):
        make_event("AGENT_SLEEP", "agent",
                   {"agent": "a", "reason": "r", "check_cmd": "c", "duration_s": 60})


def test_all_required_fields_accepted():
    evt = make_event("AGENT_FAILED", "coding_agent", {
        "task_id": "t1", "agent": "coding_agent",
        "failure_summary": "f", "reflection": "r", "confidence": 0.3,
        "attempts": ["a", "b"],
    }, wake_at=None)
    validate_event(evt)


# ═══════════════════════════════════════════════════════
# 2. SQLiteEventBus — 发布/消费/确认 + 游标
# ═══════════════════════════════════════════════════════

def test_publish_assigns_id_and_status(tmp_path):
    bus = _bus(tmp_path)
    evt = make_event("MEMORY_SUMMARY", "coding_agent",
                     {"summary": "hello"})
    published = bus.publish(evt)
    assert published.id == "evt_0001"
    assert published.seq == 1
    assert _parse_seq("evt_0001") == 1
    assert _public_id(1) == "evt_0001"


def test_count_events_since_excludes_streaming_transients(tmp_path):
    """ 2026-08-14 事件风暴误报修复 (06:46 告警 3677 条实为流式 delta):

    count_events_since 只统计有语义的事件 — 流式增量 (agent_delta/assistant_delta/
    tool_start/tool_result) 每 token 一条, 是正常流量不算风暴。
    """
    from src.events.sqlite_bus import SQLiteEventBus
    bus = SQLiteEventBus(str(tmp_path / "storm.db"))
    # 语义事件
    bus.publish(make_event("MEMORY_SUMMARY", "coding_1", {"summary": "汇报"}))
    bus.publish(make_event("TASK_CREATED", "main", {"task_id": "t1", "title": "任务"}))
    # 瞬时流式事件 (模拟多 agent 同时流式输出, 每 token 一条)
    from src.interaction.protocol import EventType as ProtoEventType
    for i in range(500):
        bus.publish_standard(StandardEvent(
            source="main_7", target=None, type=ProtoEventType.agent_delta, priority=1,
            payload={"event_type": "assistant_delta", "content": "t"}))
    for i in range(300):
        bus.publish_standard(StandardEvent(
            source="main_7", target=None, type=ProtoEventType.system_event, priority=2,
            payload={"event_type": "tool_start", "tool": "file_read",
                     "tool_call_id": f"c{i}", "input": {}}))
    n = bus.count_events_since(60)
    assert n == 2, f"瞬时事件不得计入风暴统计, 实际 {n}"


def test_consume_ack_roundtrip(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "payload key 必须匹配"}))
    bus.publish(make_event("TASK_CREATED", "main", {"task_id": "t1", "title": "训练"}))

    events = bus.consume("memory_manager", capabilities={"memory"})
    assert [e.type for e in events] == ["MEMORY_SUMMARY", "TASK_CREATED"]

    # ack 后不重投
    bus.ack("memory_manager", events[0].id)
    again = bus.consume("memory_manager", capabilities={"memory"})
    assert [e.type for e in again] == ["TASK_CREATED"]
    assert bus.get_cursor("memory_manager") == 1

    bus.ack("memory_manager", events[1].id)
    assert bus.consume("memory_manager", capabilities={"memory"}) == []


def test_consume_without_ack_redelivers(tmp_path):
    """at-least-once: consume 不推进游标，未 ack 的事件重投。"""
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "x"}))
    first = bus.consume("mm", capabilities={"memory"})
    assert len(first) == 1
    second = bus.consume("mm", capabilities={"memory"})
    assert len(second) == 1  # 仍 pending，重投
    assert second[0].id == first[0].id


def test_ack_failed_skips_permanently(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "坏数据"}))
    evt = bus.consume("mm", capabilities={"memory"})[0]
    assert bus.ack("mm", evt.id, failed=True) is True
    assert bus.consume("mm", capabilities={"memory"}) == []
    stats = bus.stats()
    assert stats["by_status"]["failed"] == 1


def test_double_ack_rejected(tmp_path):
    """同一事件不能 ack 两次（防游标回退/重复处理）。"""
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "x"}))
    evt = bus.consume("mm", capabilities={"memory"})[0]
    assert bus.ack("mm", evt.id) is True
    assert bus.ack("mm", evt.id) is False  # 已 done


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_routing_target_direct(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("WAKE", "scheduler", {"agent": "a", "check_cmd": "c",
                                                 "reason": "r", "sleep_event_id": "e9"},
                           target="experiment_agent"))
    assert len(bus.consume("experiment_agent", capabilities={"experiment"})) == 1
    assert bus.consume("memory_manager", capabilities={"memory"}) == []  # 不匹配


def test_routing_capability_broadcast(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("TRAIN_COMPLETE", "watcher",
                           {"job_id": "j1", "log_path": "l", "checkpoint": "c", "run_id": "r1"},
                           capability="evaluation"))
    assert len(bus.consume("experiment_agent", capabilities={"evaluation"})) == 1
    assert bus.consume("other_agent", capabilities={"unrelated"}) == []


def test_routing_no_target_no_capability_broadcasts_to_all(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "x"}))
    # 无 target/capability → 任何消费者都可见（但 cursor 独立）
    assert len(bus.consume("consumer_a", capabilities=set())) == 1
    assert len(bus.consume("consumer_b", capabilities=set())) == 1


def test_routing_skip_advances_cursor(tmp_path):
    """路由不匹配的事件被永久跳过（推进游标），不阻塞本消费者。"""
    bus = _bus(tmp_path)
    bus.publish(make_event("TRAIN_COMPLETE", "watcher",
                           {"job_id": "j1", "log_path": "l", "checkpoint": "c", "run_id": "r1"},
                           target="experiment_agent"))
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "x"}))
    # memory_manager 看不到 TRAIN_COMPLETE（target 别人），但能看到后面的 MEMORY_SUMMARY
    events = bus.consume("memory_manager", capabilities={"memory"})
    assert [e.type for e in events] == ["MEMORY_SUMMARY"]
    # 且游标已跳过 TRAIN_COMPLETE
    assert bus.get_cursor("memory_manager") == 1


def test_consume_event_types_filters_and_advances_cursor(tmp_path):
    """B6: event_types 过滤 — 类型不匹配的事件被跳过(推进游标), 消费者不再卡死。"""
    bus = _bus(tmp_path)
    bus.publish_standard(StandardEvent(
        source="human", target="main", type="human_request", priority=3,
        payload={"content": "人消息"}))
    bus.publish(make_event("PLAN_READY", "planner",
                           {"collab_id": "c1", "plan": []}, target="main"))
    # orchestrator 只消费协作事件: human_request 跳过(推进游标), PLAN_READY 收下
    events = bus.consume("main", capabilities={"coordinate", "collab"},
                         event_types={"PLAN_READY", "TASK_CONFIRMED"})
    assert [e.type for e in events] == ["PLAN_READY"]
    # human_request 已被跳过推进游标 → 不再反复重投 (防 orchestrator 死循环)
    assert bus.get_cursor("main") == 1
    # main AgentLoop (消费身份 main_1, event_types=human + target_aliases=main):
    #   PLAN_READY 类型被过滤, human_request 收到 — 两消费者独立游标互不吞事件
    events2 = bus.consume("main_1", event_types={"human_request"},
                          target_aliases={"main"})
    assert [e.type for e in events2] == ["human_request"]


def test_routing_group_name_resolves_via_agent_resolver(tmp_path):
    """B10: target=组名 ("coding") 经 agent_resolver 解析到 Manager id (coding_1)。"""
    class _Res:
        def get(self, aid):
            return None
        def list_agents(self):
            class _A:
                id = "coding_1"
                template_id = "coding"
                status = type("S", (), {"value": "ready"})()
            return [_A()]
    bus = SQLiteEventBus(tmp_path / "eb2.db",
                         agent_resolver=lambda aid: next(
                             (a for a in _Res().list_agents()
                              if a.id == aid or a.template_id == aid), None))
    bus.publish_standard(StandardEvent(
        source="human", target="coding", type="human_request", priority=3,
        payload={"content": "改代码"}))
    # coding_1 能消费 target="coding" 的组名消息
    assert len(bus.consume("coding_1")) == 1


def test_consume_targeted_mismatch_kept_for_other_consumer(tmp_path):
    """B11: 定向事件被消费者 A 跳过(推进A游标), 消费者 B (目标) 仍按自己游标读到。"""
    bus = _bus(tmp_path)
    bus.publish(make_event("TRAIN_COMPLETE", "watcher",
                           {"job_id": "j1", "log_path": "l", "checkpoint": "c", "run_id": "r1"},
                           target="experiment_agent"))
    # A 先 drain 跳过 (游标推进), B (experiment_agent) 独立游标仍能读到
    bus.consume("other_agent", capabilities=set())
    assert len(bus.consume("experiment_agent")) == 1


# ═══════════════════════════════════════════════════════
# 4. wake_at 定时可见
# ═══════════════════════════════════════════════════════

def test_wake_at_future_invisible_then_visible(tmp_path):
    bus = _bus(tmp_path)
    future = (datetime.now() + timedelta(hours=1)).isoformat()
    past = (datetime.now() - timedelta(hours=1)).isoformat()
    bus.publish(make_event("AGENT_SLEEP", "coding_agent",
                           {"agent": "coding_agent", "reason": "等训练",
                            "check_cmd": "check", "duration_s": 3600},
                           wake_at=future))
    assert bus.consume("scheduler", capabilities=set()) == []  # 未到点不可见

    bus.publish(make_event("WAKE", "scheduler",
                           {"agent": "coding_agent", "check_cmd": "check",
                            "reason": "到点", "sleep_event_id": "e1"},
                           wake_at=past))
    events = bus.consume("scheduler", capabilities=set())
    assert [e.type for e in events] == ["WAKE"]  # 到点的可见，未到点的仍不可见


def test_wake_at_does_not_block_later_events_or_orphan_gated(tmp_path):
    """未到点的事件不阻挡其后事件的投递，且 ack 后事件不被孤儿化。



    """
    bus = _bus(tmp_path)
    future = (datetime.now() + timedelta(hours=1)).isoformat()
    bus.publish(make_event("AGENT_SLEEP", "coding_agent",
                           {"agent": "coding_agent", "reason": "等训练", "check_cmd": "c",
                            "duration_s": 3600},
                           wake_at=future))
    bus.publish(make_event("MEMORY_SUMMARY", "other", {"summary": "x"}))

    # 后续事件仍可见（不 FIFO 阻塞）
    events = bus.consume("scheduler", capabilities=set())
    assert [e.type for e in events] == ["MEMORY_SUMMARY"]

    # ack 后游标不得越过未到点的 AGENT_SLEEP（不孤儿化）
    bus.ack("scheduler", events[0].id)
    assert bus.get_cursor("scheduler") == 0  # 被 AGENT_SLEEP barrier 挡住

    # 到点后 AGENT_SLEEP 才可见
    assert bus.consume("scheduler", capabilities=set()) == []
    past = (datetime.now() - timedelta(minutes=1)).isoformat()
    with bus._connect() as conn:
        conn.execute("UPDATE events SET wake_at = ? WHERE type = 'AGENT_SLEEP'", (past,))
        conn.commit()
    assert [e.type for e in bus.consume("scheduler", capabilities=set())] == ["AGENT_SLEEP"]


# ═══════════════════════════════════════════════════════
# 5. 统计 + 配置切换
# ═══════════════════════════════════════════════════════

def test_stats(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "x"}))
    stats = bus.stats()
    assert stats["backend"] == "sqlite"
    assert stats["total"] == 1
    assert stats["by_status"]["pending"] == 1


def test_sweep_stale_cursors(tmp_path):
    """P5-22 (2026-08-05): 死游标按 last_seen 心跳清理 — 活跃消费者不被误清, 死亡消费者删行。"""
    import time as _time
    bus = _bus(tmp_path)
    bus.consume("alive", capabilities={"scheduler"}, limit=1)   # 登记 + 心跳
    # 手动把 "dead" 游标心跳改成 2h 前 (模拟已停机消费者)
    with bus._lock, bus._connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO consumer_cursors (consumer_id, last_read_id, last_seen) "
            "VALUES ('dead', 0, ?)", (_time.time() - 7200,))
        conn.commit()
    n = bus.sweep_stale_cursors(older_than_s=3600)
    assert n >= 1
    stats = bus.stats()
    assert "dead" not in stats["consumers"]
    assert "alive" in stats["consumers"]  # 活跃消费者不被误清
    # 孤儿事件: target=dead (无消费者) → sweep_orphans 应清掉
    evt = bus.publish(make_event("MEMORY_SUMMARY_ACK", "coding_1",
                                 {"orig_event_id": "x"}, target="dead"))
    assert bus.sweep_orphans() == 1


def test_build_bus_from_config(tmp_path):
    from src.events.sqlite_bus import build_bus
    from src.events.interface import IEventBus

    bus = build_bus({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "cfg.db")}})
    assert isinstance(bus, IEventBus)
    assert str(bus.db_path) == str(tmp_path / "cfg.db")


def test_build_bus_unknown_backend_errors():
    from src.events.sqlite_bus import build_bus
    import pytest as _pytest

    with _pytest.raises(ValueError):
        build_bus({"backend": "kafka"})


# ═══════════════════════════════════════════════════════
# 6. peek — 只读查看不推进游标 (IEventBus / 恢复协议检查)
# ═══════════════════════════════════════════════════════

def test_peek_does_not_advance_cursor(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "x"}))
    peeked = bus.peek("mm", capabilities={"memory"})
    assert [e.type for e in peeked] == ["MEMORY_SUMMARY"]
    assert bus.get_cursor("mm") == 0  # peek 不推进游标
    # consume 仍能看到同一事件（未 ack、未跳过）
    assert len(bus.consume("mm", capabilities={"memory"})) == 1


def test_peek_does_not_change_status(tmp_path):
    bus = _bus(tmp_path)
    bus.publish(make_event("TASK_CREATED", "main", {"task_id": "t1", "title": "x"}))
    bus.peek("mm", capabilities=set())
    assert bus.stats()["by_status"]["pending"] == 1  # 未被标记 done/failed


def test_task_created_layered_fields(tmp_path):
    """分层 agent 通电 (29  扩展): TASK_CREATED 接受 assignee_template/agent_id/worker_type。"""
    bus = _bus(tmp_path)
    evt = bus.publish(make_event(
        "TASK_CREATED", "main_1", priority=3,
        payload={"task_id": "t1", "title": "调研", "assignee_template": "research",
                 "agent_id": "main_1", "worker_type": "research", "project": "DemoLab"},
    ))
    assert evt is not None
    # 广播事件 (无 target/capability) 任意消费者可见
    seen = bus.consume("scheduler", capabilities={"scheduler"})
    assert any(e.id == evt.id for e in seen)
