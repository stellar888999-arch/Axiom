"""


全链路 (真实组件 + mock API 引擎, 不消耗真实 token):
  人 → POST /api/v2/messages (v2 HTTP 入口, N9)
      → StandardEvent(human_request) → System Bus (publish_standard, N2)
      → Group Bus (coding 组, N3)
      → AgentLoop (N4) → InteractionLoop (N1) → ApiLoopEngine (mock, N5)
      → 回复 agent_report → EventStreamHub (frontend, N1) → 人

覆盖: HTTP 层 → 总线 → 组总线 → Agent 主循环 → API 引擎 → 前端推送 的完整闭环。
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest

from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.daemon import AgentThreadPool, build_agent_loop
from src.events.sqlite_bus import SQLiteEventBus
from src.interaction.frontend import EventStreamHub
from src.interaction.protocol import EventType, StandardEvent
from src.model_adapter.base import ModelResponse
from src.server.api_server import APIHandler


class FakeEngine:
    """返回固定最终文本 — 单轮完成 (不用真实 DeepSeek API)。"""

    def __init__(self, text="已完成, 正在等待下一步指令"):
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
    reg.register_core("main", "主协调", manager_id="main")
    coding = reg.spawn_worker("coding", "代码手", manager_id="main")
    reg.transition(coding.id, AgentStatus.READY)
    return reg


def _coding(registry: AgentRegistry):
    return [a for a in registry.list_agents() if a.template_id == "coding"][0]


def _v2_handler(api_server, bus, body: dict):
    """无 socket 构造 APIHandler — POST /api/v2/messages。"""
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    h = APIHandler.__new__(APIHandler)
    h.command = "POST"
    h.path = "/api/v2/messages"
    h.requestline = f"POST /api/v2/messages HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.protocol_version = "HTTP/1.1"
    h.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
    h.rfile = io.BytesIO(raw)
    h.wfile = io.BytesIO()
    h.server = None
    return h


class TestFullChain:
    def test_human_message_full_chain(self, bus, registry, tmp_path, monkeypatch):
        """人 → v2 HTTP → System Bus → Group Bus → AgentLoop → API 引擎 → 回复 frontend。"""
        import src.server.api_server as api_server

        coding = _coding(registry)

        # ① 前端订阅
        frontend = EventStreamHub()
        received: list[StandardEvent] = []
        frontend.subscribe(received.append)

        # ② 接线 coding AgentLoop (真实组件, 引擎 mock)
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine(text="编码任务完成"))

        # ③ 线程池驱动主循环
        pool = AgentThreadPool(max_workers=2)
        pool.submit(loop)

        # ④ HTTP v2 入口发布人消息 (monkeypatch bus → 真实联调 bus)
        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        h = _v2_handler(api_server, bus,
                        {"content": "帮我修 controller.py 的 bug", "target": coding.id})
        h.do_POST()
        resp = json.loads(h.wfile.getvalue().decode("utf-8").split("\r\n\r\n", 1)[1])
        assert resp["ok"] is True
        assert resp["protocol_type"] == "human_request"

        # ⑤ 事件确实入 System Bus (target=coding_1)
        evts = bus.list_events()
        assert len(evts) == 1
        assert evts[0].type == "human_request"
        assert evts[0].target == coding.id

        # ⑥ AgentLoop 处理 (drain Group Bus → API → 回复) — 等线程池处理完
        deadline = time.time() + 6
        while time.time() < deadline and not received:
            pool.monitor()
            time.sleep(0.05)

        # ⑦ 前端收到 agent_report 回复
        assert received, "全链路未在超时内回复"
        reply = received[0]
        assert reply.type == EventType.agent_report
        assert "编码任务完成" in reply.payload["content"]

        # ⑧ 输入已 ack (at-least-once: 不再重投)
        after_ack = bus.list_events(after_seq=evts[0].seq)
        assert len(after_ack) == 0, f"ack 后不应有重投事件, 实际 {len(after_ack)}"

        pool.shutdown()

    def test_full_chain_direct_loop_drive(self, bus, registry, monkeypatch):
        """不经线程池, 直接 run_once 驱动 — 细粒度断言 (HTTP → run_once → 回复)。"""
        import src.server.api_server as api_server

        coding = _coding(registry)
        frontend = EventStreamHub()
        received: list[StandardEvent] = []
        frontend.subscribe(received.append)
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine(text="OK"))

        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        h = _v2_handler(api_server, bus, {"content": "你好", "target": coding.id})
        h.do_POST()

        handled = loop.run_once()
        assert handled == 1, "AgentLoop 应消费 1 条 human_request"
        assert len(received) == 1
        assert received[0].type == EventType.agent_report

        #   任务结束自动汇报 MEMORY_SUMMARY 是合法产物 (system_bus=bus → 广播进同 bus)。
        leftover = loop.group_bus.drain()
        assert not any(e.type == EventType.human_request for e in leftover), \
            f"human_request 被重投: {leftover}"

    def test_human_message_targets_main_default(self, bus, registry, monkeypatch):
        """缺省 target → main (人消息默认进主组)。"""
        import src.server.api_server as api_server

        coding = _coding(registry)
        frontend = EventStreamHub()
        loop = build_agent_loop(coding, bus, registry, frontend,
                                api_engine=FakeEngine())
        monkeypatch.setattr(api_server, "get_event_bus", lambda: bus)
        h = _v2_handler(api_server, bus, {"content": "默认目标"})
        h.do_POST()
        resp = json.loads(h.wfile.getvalue().decode("utf-8").split("\r\n\r\n", 1)[1])
        assert resp["target"] == "main"
        evts = bus.list_events()
        assert evts[0].target == "main"


class TestProductionWiring:
    """N8 收尾生产接线 (v2.0 AgentLoop + 双通道回复)。"""

    def test_reply_to_bus_when_no_frontend(self, bus, registry):
        """生产 daemon: AgentLoop 无 frontend → 回复落 System Bus (agent_report 可查)。"""
        coding = _coding(registry)
        # 不传 frontend → 生产语义
        loop = build_agent_loop(coding, bus, registry, None,
                                api_engine=FakeEngine(text="生产回复"))
        bus.publish_standard(StandardEvent(
            source="human", target=coding.id, type=EventType.human_request,
            priority=3, payload={"content": "你好"}))
        handled = loop.run_once()
        assert handled == 1
        # 回复已落 bus: 域类型 assistant_text (协议类型 agent_report), target=human
        evts = bus.list_events()
        reports = [e for e in evts
                   if e.type == "assistant_text" or getattr(e, "protocol_type", "") == "agent_report"]
        assert reports, "无 frontend 时回复应落 System Bus"
        assert "生产回复" in reports[-1].payload.get("content", "")

    def test_build_agent_pool_wires_templates(self, bus, registry):
        """build_agent_pool: 给 coding/research 模板接线 AgentLoop + 线程池驱动。"""
        from src.daemon import build_agent_pool

        # registry fixture 已有 main + coding (READY); 补 research 并置 READY
        from src.agent.models import AgentStatus
        reg2 = registry
        coding = _coding(reg2)
        r = next((a for a in reg2.list_agents() if a.template_id == "research"), None)
        if r is None:
            r = reg2.spawn_worker("research", "调研员", manager_id="main")
        if str(r.status) != "ready":
            reg2.transition(r.id, AgentStatus.READY)

        # engine_factory: 测试注入 FakeEngine (build_agent_pool 生产用默认 DeepSeek 引擎)
        pool = build_agent_pool(bus, reg2, ["coding", "research"],
                                engine_factory=lambda a: FakeEngine(text="池驱动"))
        try:
            # 两个模板都接上 AgentLoop
            assert "coding" in {l._role for l, _ in pool.loops.values()}
            assert "research" in {l._role for l, _ in pool.loops.values()}
            # 驱动: 发消息给 coding → 线程池处理 → 回复落 bus
            bus.publish_standard(StandardEvent(
                source="human", target=coding.id, type=EventType.human_request,
                priority=3, payload={"content": "测试池"}))
            import time
            deadline = time.time() + 5
            got_reply = False
            while time.time() < deadline:
                pool.monitor()
                time.sleep(0.05)
                reports = [e for e in bus.list_events() if e.type == "assistant_text"]
                if reports:
                    got_reply = True
                    break
            assert got_reply, "build_agent_pool 驱动 AgentLoop 未回复"
        finally:
            pool.stop_all()
            pool.shutdown()
