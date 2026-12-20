"""Debug 接口测试 — src/server/debug_api.py (2026-08-10 用户拍板"替代写脚本调试")

覆盖:
  1. debug_events — 事件流查看 (按 status/type/source 过滤, 替代 check_bus 直连 SQLite)
  2. debug_system — 系统状态 (daemon/agent/bus/水位)
  3. debug_collab — 协作/异常 (collab_state + failed + poison)
  4. debug_selfcheck — 全链路自检 (健康断言一键跑)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event
from src.server import debug_api


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    b = SQLiteEventBus(tmp_path / "evt.db")
    # 种几条不同状态的事件
    b.publish(make_event("MEMORY_SUMMARY", "coding_1", {"summary": "a", "trigger": "manual"}))
    b.publish(make_event("TASK_CREATED", "main_1", {"task_id": "t1", "title": "x"}))
    evts = b.list_events()
    return b


def test_debug_events_filters_by_status(bus):
    d = debug_api.debug_events(bus, {"status": "pending", "limit": "50"})
    assert d["count"] >= 2
    assert all(e["status"] == "pending" for e in d["events"])
    # by_status 汇总在
    assert d["by_status"]["pending"] >= 2


def test_debug_events_filters_by_type(bus):
    d = debug_api.debug_events(bus, {"type": "TASK_CREATED"})
    assert d["count"] == 1
    assert d["events"][0]["type"] == "TASK_CREATED"


def test_debug_events_filters_by_source(bus):
    d = debug_api.debug_events(bus, {"source": "coding_1"})
    assert d["count"] == 1
    assert d["events"][0]["source"] == "coding_1"


def test_debug_events_limit(bus):
    d = debug_api.debug_events(bus, {"limit": "1"})
    assert len(d["events"]) == 1


def test_debug_system_reports_state(bus, tmp_path):
    d = debug_api.debug_system(bus)
    assert d["ok"] is True
    assert "bus" in d and "by_status" in d["bus"]
    assert "daemon" in d
    assert "memory_entries" in d
    # bus 状态里能看到种的事件
    assert d["bus"]["total"] >= 2


def test_debug_collab_reports_state(bus, tmp_path):
    d = debug_api.debug_collab()
    assert d["ok"] is True
    # 端点结构完整 (即便目录为空也不崩)
    assert "collab_state" in d
    assert "failed_events" in d
    assert "poison_events" in d


def test_debug_selfcheck_checks_run(bus, tmp_path):
    d = debug_api.debug_selfcheck(bus)
    assert d["total"] >= 4
    assert "daemon" in [c["name"] for c in d["checks"]]
    assert "bus" in [c["name"] for c in d["checks"]]
    assert "memory" in [c["name"] for c in d["checks"]]
    # bus 检查必过 (bus 可用)
    bus_check = next(c for c in d["checks"] if c["name"] == "bus")
    assert bus_check["ok"] is True
