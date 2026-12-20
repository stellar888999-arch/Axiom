"""


覆盖:
  SQLiteEventBus.list_events — 事件流查询 (Group 对话视图/SSE 轮询后端)
  POST /api/v2/messages      — 人发消息 → human_request → System Bus
  GET  /api/v2/groups        — Group 列表 (一个 Group = 一个 Manager 自治边界)
  GET  /api/v2/events        — Group 事件流查询
  GET  /api/v2/events/stream — SSE 推送 StandardEvent 流
  POST /api/v2/events        — 通用发布 (S8 身份 + 跨 Group 控制校验)
  辅助 _event_to_dict / _parse_event_seq / _group_members


  APIHandler.__new__ + 手动设置 path/headers/rfile/wfile (send_response 写 wfile)。
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event
from src.server.api_server import (
    APIHandler,
    _event_to_dict,
    _group_members,
    _parse_event_seq,
    _resolve_group_target,
    _sanitize_project,
    _validate_tool_path,
)
from src.interaction.protocol import EventType, StandardEvent


# ── 测试工具 ──────────────────────────────────────────────

def _handler(api_server, bus, method="GET", path="/", body=None, headers=None):
    """无 socket 构造 APIHandler — 直调 do_GET/do_POST。"""
    raw = b"" if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    h = APIHandler.__new__(APIHandler)
    h.command = method
    h.path = path
    h.requestline = f"{method} {path} HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.protocol_version = "HTTP/1.1"
    h.headers = {"Content-Length": str(len(raw)),
                 "Content-Type": "application/json",
                 **(headers or {})}
    h.rfile = io.BytesIO(raw)
    h.wfile = io.BytesIO()
    h.server = None
    return h


def _parse_json(wfile: io.BytesIO) -> dict:
    """从 wfile 字节取 JSON body (跳过 HTTP 头)。"""
    data = wfile.getvalue()
    idx = data.find(b"\r\n\r\n")
    return json.loads(data[idx + 4:].decode("utf-8"))


class FakeAgent:
    def __init__(self, aid, mgr, template, name="", status="ready", project=""):
        self.id = aid
        self.manager_id = mgr
        self.template_id = template
        self.name = name
        self.status = SimpleNamespace(value=status)
        self.project = project


class FakeRegistry:
    def __init__(self, agents):
        self._agents = agents

    def reload(self, skip_tokens: bool = False):
        pass  # P3-14: 匹配生产签名 — _handle_v2_groups 高频 GET 用 skip_tokens=True

    def list_agents(self):
        return self._agents

    def get(self, aid):
        return next((a for a in self._agents if a.id == aid), None)


@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def v2_api(monkeypatch, bus):
    """monkeypatch get_event_bus → 测试 bus; 返回 (handler 构造器, bus)。"""
    import src.server.api_server as api_server

    monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
    return api_server, bus


# ── 辅助函数 ─────────────────────────────────────────────

class TestHelpers:
    def test_event_to_dict_domain_event(self, bus):
        """域事件 → 两层字段: type=协议类型 + payload.event_type=域类型。"""
        evt = bus.publish(make_event(
            "TASK_CREATED", source="main", target="coding_1", priority=3,
            payload={"task_id": "t1", "title": "改 bug"}))
        d = _event_to_dict(evt)
        assert d["type"] == "agent_delegate"          # 协议类型 (推导)
        assert d["payload"]["event_type"] == "TASK_CREATED"  # 域类型
        assert d["target"] == "coding_1"
        assert d["source"] == "main"
        assert d["seq"] == evt.seq

    def test_event_to_dict_protocol_event(self, bus):
        """无域事件 (human_request) → type=协议类型本身, payload 原样。"""
        se = StandardEvent(source="human", target="main", type=EventType.human_request,
                           priority=3, payload={"content": "你好"})
        evt = bus.publish_standard(se)
        d = _event_to_dict(evt)
        assert d["type"] == "human_request"
        assert d["protocol_type"] == "human_request"
        assert d["payload"] == {"content": "你好"}
        assert "event_type" not in d["payload"]

    def test_parse_event_seq(self):
        assert _parse_event_seq(None) == 0
        assert _parse_event_seq("") == 0
        assert _parse_event_seq("0") == 0
        assert _parse_event_seq("42") == 42
        assert _parse_event_seq("evt_0042") == 42
        assert _parse_event_seq("evt_9999") == 9999
        assert _parse_event_seq("abc") == 0
        assert _parse_event_seq("-5") == 0

    def test_group_members(self, bus):
        """Group 成员 = manager 身份 + 直接 workers (B7: main 不收 workers)。"""
        reg = FakeRegistry([
            FakeAgent("main_1", "main", "main", name="主协调"),
            FakeAgent("coding_1", "main", "coding", name="代码手"),
            FakeAgent("research_1", "research", "research", name="研究员"),
        ])
        main = _group_members(reg, "main")
        assert main == {"main", "main_1"}  # B7: coding_1 不再串进 main 视图
        assert "coding_1" not in main
        assert "research_1" not in main
        research = _group_members(reg, "research")
        assert research == {"research", "research_1"}

    def test_group_members_registry_error_fallback(self):
        class Boom:
            def list_agents(self):
                raise RuntimeError("db lock")
        assert _group_members(Boom(), "main") == {"main"}

    def test_sanitize_project_rejects_traversal(self):
        """C6: project 参数路径穿越防护 — `..` 越界拒绝; 绝对项目路径保留 (功能需要)。"""
        assert _sanitize_project("my-project") == "my-project"
        assert _sanitize_project("") == ""
        assert _sanitize_project("C:/Users/demo/projects/DemoLab") == "C:/Users/demo/projects/DemoLab"  # 绝对路径合法
        for bad in ("..", "../..", "a/../../b", "C:/x/../../etc"):
            try:
                _sanitize_project(bad)
            except ValueError:
                continue  # 期望拒绝 (含 ..)
            raise AssertionError(f"project {bad!r} 应被拒绝 (C6)")

    def test_validate_tool_path_sandbox(self, monkeypatch, tmp_path):
        """C5: file_* 工具 path 沙箱 — 框架级 agent 只允许 PROJECT_ROOT 内。"""
        import src.server.api_server as api_server
        from pathlib import Path
        root = Path(__file__).parent.parent  # 项目根
        monkeypatch.setattr(api_server, "PROJECT_ROOT", root)
        agent = SimpleNamespace(project="")
        # 项目根内 → 通过
        assert _validate_tool_path("file_read", {"path": str(root / "README.md")}, agent) is None
        # 根外 (父目录) → 拒绝
        err = _validate_tool_path("file_read", {"path": str(root.parent / "secret.txt")}, agent)
        assert err is not None and "C5" in err
        # 非路径工具 → 不拦截
        assert _validate_tool_path("shell", {"cmd": "ls"}, agent) is None


# ── SQLiteEventBus.list_events ───────────────────────────

class TestListEvents:
    def test_list_all_after_seq(self, bus):
        e1 = bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "a"}))
        e2 = bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "b"}))
        got = bus.list_events(after_seq=0)
        assert [e.id for e in got] == [e1.id, e2.id]
        # after 第一个 → 只返回第二个
        got2 = bus.list_events(after_seq=e1.seq)
        assert [e.id for e in got2] == [e2.id]

    def test_list_group_filter_member_and_broadcast(self, bus):
        # 定向 member
        bus.publish_standard(StandardEvent(
            source="human", target="coding_1", type=EventType.human_request, priority=3,
            payload={"content": "改代码"}))
        # 定向其他组
        bus.publish_standard(StandardEvent(
            source="human", target="research_1", type=EventType.human_request, priority=3,
            payload={"content": "查资料"}))
        # 广播 (无 target, 协议事件不查 29 域注册表)
        bus.publish_standard(StandardEvent(
            source="system", target=None, type=EventType.system_event, priority=4,
            payload={"note": "系统通知"}))
        got = bus.list_events(group_members={"coding_1"})
        targets = {e.target for e in got}
        assert targets == {"coding_1", None}   # 定向本组 + 广播
        assert "research_1" not in targets

    def test_list_limit(self, bus):
        for i in range(5):
            bus.publish_standard(StandardEvent(
                source="human", target="main", type=EventType.human_request, priority=3,
                payload={"content": str(i)}))
        assert len(bus.list_events(limit=2)) == 2


# ── POST /api/v2/messages ────────────────────────────────

class TestV2PostMessage:
    def test_publishes_human_request(self, v2_api):
        api_server, bus = v2_api
        h = _handler(api_server, bus, "POST", "/api/v2/messages",
                     body={"content": "帮我优化抓取策略", "target": "main"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["ok"] is True
        assert resp["protocol_type"] == "human_request"
        assert resp["target"] == "main"
        # 事件确实入库
        evts = bus.list_events()
        assert len(evts) == 1
        assert evts[0].type == "human_request"
        assert evts[0].source == "human"
        assert evts[0].payload["content"] == "帮我优化抓取策略"

    def test_default_target_main(self, v2_api):
        api_server, bus = v2_api
        h = _handler(api_server, bus, "POST", "/api/v2/messages", body={"content": "hi"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["target"] == "main"

    def test_post_message_group_name_resolves_to_manager(self, v2_api, monkeypatch):
        """B8: target=组名 ("coding") → POST 解析成 Manager id (coding_1)。"""
        api_server, bus = v2_api
        monkeypatch.setattr(api_server, "get_agent_registry", lambda: FakeRegistry([
            FakeAgent("coding_1", "main", "coding"),
        ]))
        h = _handler(api_server, bus, "POST", "/api/v2/messages",
                     body={"content": "改代码", "target": "coding"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["target"] == "coding_1"
        evts = bus.list_events()
        assert evts[0].target == "coding_1"  # 入库 target = 消费者 id, 非组名

    def test_project_wrong_template_project_redirected(self, v2_api, monkeypatch):
        """  第二轮 (用户反馈"没解决"): target 存在但指向**别的项目**的
        隔离模板 (例: 前端 selection 残留选到 E2E_TEST_PROJ_A 的 main_2) + 消息
        proj=REAL_PROJ → 隔离模板严格按项目过滤 → 消息掉虚空无人回复。
        兜底: 隔离模板 project ≠ 消息 project → 重定向本项目 main。"""
        api_server, bus = v2_api
        monkeypatch.setattr(api_server, "get_agent_registry", lambda: FakeRegistry([
            FakeAgent("main_2", "main_2", "main", project="E2E_TEST_PROJ_A"),
            FakeAgent("main_3", "main_3", "main", project="REAL_PROJ"),
            FakeAgent("planner_2", "main_2", "planner", project="E2E_TEST_PROJ_A"),
        ]))
        h = _handler(api_server, bus, "POST", "/api/v2/messages",
                     body={"content": "hi", "target": "main_2", "project": "REAL_PROJ"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["target"] == "main_3"  # 重定向到 REAL_PROJ 的 main
        evts = bus.list_events()
        assert evts[0].target == "main_3"

    def test_project_worker_target_not_redirected(self, v2_api, monkeypatch):
        """全局 worker (coding/research/experiment) 跨项目复用是设计 —
        target=coding_1 + 消息 proj=P 不重定向 (委派链跨项目可达)。"""
        api_server, bus = v2_api
        monkeypatch.setattr(api_server, "get_agent_registry", lambda: FakeRegistry([
            FakeAgent("main_2", "main_2", "main", project="E2E_TEST_PROJ_A"),
            FakeAgent("coding_1", "main", "coding"),
        ]))
        h = _handler(api_server, bus, "POST", "/api/v2/messages",
                     body={"content": "改代码", "target": "coding_1",
                           "project": "REAL_PROJ"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["target"] == "coding_1"

    def test_missing_content_400(self, v2_api):
        api_server, bus = v2_api
        h = _handler(api_server, bus, "POST", "/api/v2/messages", body={})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert "content" in resp.get("error", "")
        assert len(bus.list_events()) == 0

    def test_bad_priority_400(self, v2_api):
        api_server, bus = v2_api
        h = _handler(api_server, bus, "POST", "/api/v2/messages",
                     body={"content": "hi", "priority": 99})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp.get("error")
        assert len(bus.list_events()) == 0


# ── GET /api/v2/events ───────────────────────────────────

class TestV2EventsQuery:
    def test_returns_published_events(self, v2_api):
        api_server, bus = v2_api
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "查资料"}))
        h = _handler(api_server, bus, "GET", "/api/v2/events")
        h.do_GET()
        resp = _parse_json(h.wfile)
        assert resp["count"] == 1
        ev = resp["events"][0]
        assert ev["type"] == "human_request"
        assert ev["payload"]["content"] == "查资料"

    def test_group_filter(self, v2_api, monkeypatch):
        """B7: main 视图不串 worker 定向消息; coding 组视图能看到 coding_1。"""
        api_server, bus = v2_api
        bus.publish_standard(StandardEvent(
            source="human", target="coding_1", type=EventType.human_request, priority=3,
            payload={"content": "改代码"}))
        bus.publish_standard(StandardEvent(
            source="human", target="research_1", type=EventType.human_request, priority=3,
            payload={"content": "查资料"}))
        monkeypatch.setattr(api_server, "get_agent_registry", lambda: FakeRegistry([
            FakeAgent("coding_1", "main", "coding"),
            FakeAgent("research_1", "research", "research"),
        ]))
        # main 视图: coding_1/research_1 定向消息都不显示 (B7 串线修复)
        h = _handler(api_server, bus, "GET", "/api/v2/events?group=main")
        h.do_GET()
        resp = _parse_json(h.wfile)
        assert resp["count"] == 0
        # coding 组视图: 能看到 coding_1 定向消息, 看不到 research_1
        h2 = _handler(api_server, bus, "GET", "/api/v2/events?group=coding")
        h2.do_GET()
        resp2 = _parse_json(h2.wfile)
        assert resp2["count"] == 1
        assert resp2["events"][0]["target"] == "coding_1"

    def test_after_pagination(self, v2_api):
        api_server, bus = v2_api
        e1 = bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "1"}))
        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "2"}))
        h = _handler(api_server, bus, "GET", f"/api/v2/events?after={e1.seq}")
        h.do_GET()
        resp = _parse_json(h.wfile)
        assert resp["count"] == 1
        assert resp["events"][0]["payload"]["content"] == "2"


# ── GET /api/v2/groups ───────────────────────────────────

class TestV2Groups:
    def test_groups_from_registry(self, v2_api, monkeypatch):
        """对齐真实 registry: main group 收录 main_1 + 直属 workers;
        非 main 组 id = manager 实例 id (research_1), 收录其 workers。"""
        api_server, bus = v2_api
        monkeypatch.setattr(api_server, "get_agent_registry", lambda: FakeRegistry([
            FakeAgent("main_1", "main", "main", name="主协调"),
            FakeAgent("coding_1", "main", "coding", name="代码手"),
            FakeAgent("research_1", "main", "research", name="研究员"),   # research manager, main 直属
            FakeAgent("research_2", "research_1", "research", name="研究员2"),  # research_1 的 worker
        ]))
        h = _handler(api_server, bus, "GET", "/api/v2/groups")
        h.do_GET()
        resp = _parse_json(h.wfile)
        groups = {g["id"]: g for g in resp["groups"]}
        assert "main" in groups
        assert groups["main"]["worker_count"] == 3        # main_1 + coding_1 + research_1
        assert groups["research_1"]["worker_count"] == 1  # research_2
        assert groups["research_1"]["name"] == "研究员"
        assert groups["research_1"]["status"] == "ready"

    def test_groups_registry_unavailable(self, v2_api, monkeypatch):
        api_server, bus = v2_api

        def boom():
            raise RuntimeError("db lock")
        monkeypatch.setattr(api_server, "get_agent_registry", boom)
        h = _handler(api_server, bus, "GET", "/api/v2/groups")
        h.do_GET()
        resp = _parse_json(h.wfile)
        assert resp["groups"][0]["id"] == "main"  # 兜底


# ── GET /api/v2/events/stream (SSE) ──────────────────────

class TestV2EventsStream:
    def test_sse_pushes_events_then_stops(self, v2_api, monkeypatch):
        api_server, bus = v2_api
        import src.server.api_server as mod

        bus.publish_standard(StandardEvent(
            source="human", target="main", type=EventType.human_request, priority=3,
            payload={"content": "SSE 消息"}))
        # 一进 time.sleep 就抛 StopIteration → 退出无限循环 (不真睡)
        monkeypatch.setattr(mod.time, "sleep",
                            lambda _: (_ for _ in ()).throw(StopIteration()))
        h = _handler(api_server, bus, "GET", "/api/v2/events/stream")
        with pytest.raises(StopIteration):
            h.do_GET()
        body = h.wfile.getvalue()
        assert b"text/event-stream" in body
        assert b"data: " in body
        # 提取事件 JSON
        payloads = [ln[6:] for ln in body.decode("utf-8").splitlines()
                    if ln.startswith("data: ")]
        assert payloads, "SSE 应至少推送一条事件"
        ev = json.loads(payloads[0])
        assert ev["type"] == "human_request"
        assert ev["payload"]["content"] == "SSE 消息"


# ── POST /api/v2/events ──────────────────────────────────

class TestV2PostEvent:
    def test_publish_system_event(self, v2_api):
        api_server, bus = v2_api
        h = _handler(api_server, bus, "POST", "/api/v2/events",
                     body={"type": "system_event", "target": "main",
                           "payload": {"event_type": "WAKE", "agent": "research_1",
                                       "check_cmd": "", "reason": "定时",
                                       "sleep_event_id": "evt_0001"}})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["ok"] is True
        assert resp["type"] == "system_event"
        evts = bus.list_events()
        assert len(evts) == 1
        assert evts[0].type == "WAKE"               # 域事件提升
        assert evts[0].protocol_type == "system_event"

    def test_unknown_type_400(self, v2_api):
        api_server, bus = v2_api
        h = _handler(api_server, bus, "POST", "/api/v2/events", body={"type": "nope"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert "未知协议类型" in resp.get("error", "")
        assert len(bus.list_events()) == 0

    def test_cross_group_control_rejected(self, tmp_path, monkeypatch):
        """控制事件 target 是 Worker 且 source ≠ manager → 422 (N2 校验兜底)。"""
        import src.server.api_server as api_server

        def resolver(agent_id):
            return (SimpleNamespace(manager_id="main", template_id="coding")
                    if agent_id == "coding_1" else None)
        bus = SQLiteEventBus(tmp_path / "evt.db", agent_resolver=resolver)
        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        h = _handler(api_server, bus, "POST", "/api/v2/events",
                     body={"type": "agent_delegate", "target": "coding_1",
                           "source": "research_1",
                           "payload": {"event_type": "TASK_CREATED", "task_id": "t1",
                                       "title": "越级派发"}})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert "跨 Group 控制拒绝" in resp.get("error", "")
        assert len(bus.list_events()) == 0

    def test_cross_group_manager_allowed(self, tmp_path, monkeypatch):
        """source == worker.manager (带 main token) → 放行 (201)。"""
        import src.server.api_server as api_server

        def resolver(agent_id):
            return (SimpleNamespace(manager_id="main", template_id="coding")
                    if agent_id == "coding_1" else None)
        bus = SQLiteEventBus(tmp_path / "evt.db", agent_resolver=resolver)
        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        monkeypatch.setattr(api_server, "_authenticate", lambda headers: "main")
        h = _handler(api_server, bus, "POST", "/api/v2/events",
                     body={"type": "agent_delegate", "target": "coding_1",
                           "source": "main",
                           "payload": {"event_type": "TASK_CREATED", "task_id": "t1",
                                       "title": "合法派发"}})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert resp["ok"] is True
        assert len(bus.list_events()) == 1

    def test_unauthenticated_source_forced_anonymous(self, tmp_path, monkeypatch):
        """C7: 无 token → source 强制 "anonymous" — 曾可伪造 source="main" 跨组派发。"""
        import src.server.api_server as api_server

        def resolver(agent_id):
            return (SimpleNamespace(manager_id="main", template_id="coding")
                    if agent_id == "coding_1" else None)
        bus = SQLiteEventBus(tmp_path / "evt.db", agent_resolver=resolver)
        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        # 无 token (caller=None) 且 body 伪造 source="main" → 强制 anonymous
        h = _handler(api_server, bus, "POST", "/api/v2/events",
                     body={"type": "agent_delegate", "target": "coding_1",
                           "source": "main",
                           "payload": {"event_type": "TASK_CREATED", "task_id": "t1",
                                       "title": "伪造派发"}})
        h.do_POST()
        # 匿名跨组控制 → 422 (跨 Group 拒绝) 或 source 强制 anonymous → 无法冒充 main
        resp = _parse_json(h.wfile)
        assert "ok" not in resp or resp.get("ok") is not True
        # 即便发布成功, source 也必须是 anonymous 而非 main
        evts = bus.list_events()
        for e in evts:
            assert e.source != "main"

    def test_s8_identity_mismatch_403(self, tmp_path, monkeypatch):
        """带 token 但 source 冒充他人 → 403 (S8 防冒充)。"""
        import src.server.api_server as api_server
        bus = SQLiteEventBus(tmp_path / "evt.db")
        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        monkeypatch.setattr(api_server, "_authenticate", lambda headers: "coding_1")
        h = _handler(api_server, bus, "POST", "/api/v2/events",
                     body={"type": "system_event", "source": "main",
                           "payload": {}},
                     headers={"X-Agent-Token": "tok"})
        h.do_POST()
        resp = _parse_json(h.wfile)
        assert "身份" in resp.get("error", "")
        assert len(bus.list_events()) == 0
