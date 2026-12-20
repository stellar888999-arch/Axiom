"""
2026-08-15 用户排查"空的系统事件": /api/workflow/events 分类 + 过滤测试。

背景 (两层事件系统): StandardEvent → to_bus_event 落库时 payload.event_type 被
pop 提升为 type 列 (域类型), protocol_type 列存协议类型。工作流面板直读 DB 行,
曾按 protocol_type 优先取显示类型 → MEMORY_SUMMARY / tool_start / tool_result
全显示成 "system_event" (空 target 刷屏)。

覆盖:
  - 域类型优先: MEMORY_SUMMARY / tool_start / tool_result 各自归类
  - 空 target 的 system_event (无 event_type) → 过滤不进工作流
  - 有 target 的 system_event → 保留
  - tool_result success/failed → 状态映射
  - 协议事件 human_request / agent_delta → 保持原有过滤行为
"""

from __future__ import annotations

import io
import json

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.interaction.protocol import EventType, StandardEvent
from src.server import api_server
from src.server.api_server import APIHandler


def _handler(method: str, path: str):
    h = APIHandler.__new__(APIHandler)
    h.command = method
    h.path = path
    h.requestline = f"{method} {path} HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.protocol_version = "HTTP/1.1"
    h.headers = {"Content-Length": "0", "Content-Type": "application/json"}
    h.rfile = io.BytesIO(b"")
    h.wfile = io.BytesIO()
    h.server = None
    return h


def _json(wfile: io.BytesIO) -> dict:
    data = wfile.getvalue()
    idx = data.find(b"\r\n\r\n")
    return json.loads(data[idx + 4:].decode("utf-8"))


@pytest.fixture
def bus(tmp_path: pytest.TempPathFactory) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def wf_api(monkeypatch, bus):
    """monkeypatch get_event_bus → 测试 bus; 返回 (api_server 模块, bus)。"""
    monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
    return api_server, bus


def _fetch(limit: int = 100) -> list[dict]:
    h = _handler("GET", f"/api/workflow/events?limit={limit}")
    h.do_GET()
    return _json(h.wfile)["events"]


class TestWorkflowEventClassification:
    def test_memory_summary_shows_as_memory_summary(self, wf_api):
        """MEMORY_SUMMARY (system_event 协议 + event_type) → 归类"记忆汇报",
        不再显示成 system_event。"""
        _, bus = wf_api
        bus.publish_standard(StandardEvent(
            source="main@Axiom", target=None, type=EventType.system_event,
            priority=3, payload={"event_type": "MEMORY_SUMMARY",
                                 "summary": "KB 去重完成", "trigger": "auto"}))
        events = _fetch()
        types = [e["event_type"] for e in events]
        assert "MEMORY_SUMMARY" in types
        assert "system_event" not in types

    def test_tool_events_classified(self, wf_api):
        """tool_start/tool_result → 各自归类, status 正确映射。"""
        _, bus = wf_api
        bus.publish_standard(StandardEvent(
            source="main@Axiom", target=None, type=EventType.system_event,
            priority=2, payload={"event_type": "tool_start", "tool": "file_read",
                                 "tool_call_id": "c1", "input": {}}))
        bus.publish_standard(StandardEvent(
            source="main@Axiom", target=None, type=EventType.system_event,
            priority=2, payload={"event_type": "tool_result", "tool": "file_read",
                                 "tool_call_id": "c1", "success": True,
                                 "output": "ok", "input": {}}))
        bus.publish_standard(StandardEvent(
            source="main@Axiom", target=None, type=EventType.system_event,
            priority=2, payload={"event_type": "tool_result", "tool": "bash",
                                 "tool_call_id": "c2", "success": False,
                                 "output": "err", "input": {}}))
        by_type: dict[str, list[dict]] = {}
        for e in _fetch():
            by_type.setdefault(e["event_type"], []).append(e)
        assert by_type.get("tool_start", [])[0]["status"] == "running"
        # 返回 desc (最新在前) → 按 tool 取
        by_tool = {e["tool"]: e for e in by_type.get("tool_result", [])}
        assert by_tool["file_read"]["status"] == "success"
        assert by_tool["bash"]["status"] == "failed"
        assert "system_event" not in by_type

    def test_memory_ack_kept(self, wf_api):
        """MEMORY_SUMMARY_ACK (谁发的谁收) 继续进工作流。"""
        _, bus = wf_api
        bus.publish_standard(StandardEvent(
            source="memory_manager", target="main@Axiom",
            type=EventType.system_event, priority=3,
            payload={"event_type": "MEMORY_SUMMARY_ACK",
                     "orig_event_id": "evt_123456"}))
        events = _fetch()
        assert "MEMORY_SUMMARY_ACK" in [e["event_type"] for e in events]


class TestWorkflowEmptyTargetFilter:
    def test_empty_target_system_event_filtered(self, wf_api):
        """无 event_type + 空 target 的 system_event (广播噪音) → 不进工作流。"""
        _, bus = wf_api
        bus.publish_standard(StandardEvent(
            source="frontend", target=None, type=EventType.system_event,
            priority=3, payload={"content": "通用系统事件"}))
        assert _fetch() == []

    def test_targeted_system_event_kept(self, wf_api):
        """有 target 的 system_event → 保留 (控制流事件仍可见)。"""
        _, bus = wf_api
        bus.publish_standard(StandardEvent(
            source="main", target="coding:g", type=EventType.system_event,
            priority=3, payload={"content": "定向通知"}))
        events = _fetch()
        assert [e["event_type"] for e in events] == ["system_event"]
        assert events[0]["agent"] == "main"

    def test_protocol_events_unaffected(self, wf_api):
        """human_request 保留; agent_delta 依旧不显示。"""
        _, bus = wf_api
        bus.publish_standard(StandardEvent(
            source="human", target="main@Axiom", type=EventType.human_request,
            priority=3, payload={"content": "你好"}))
        bus.publish_standard(StandardEvent(
            source="main@Axiom", target=None, type=EventType.agent_delta,
            priority=1, payload={"event_type": "assistant_delta", "content": "x"}))
        events = _fetch()
        types = [e["event_type"] for e in events]
        assert "human_request" in types
        assert "assistant_delta" not in types
