
#
# 覆盖:
#   1. PermissionMatrix 从 config/permissions.yaml 加载
#   2. main 能 spawn 全部下级 (根持全部可委托)
#   3. 管理层只能 spawn ⊆ 自己的 worker (research→sub_research, 不能 coding)
#   4. worker 不能 spawn (planner 无 spawn)
#   5. Scheduler 强制: 超权限的 TASK_CREATED → 拒绝 spawn (ack failed)
#   6. MA10: archiver/sub_research 模板从 yaml 加载 (管理层扩展零代码)

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.agent.permissions import PermissionMatrix
from src.agent.registry import AgentRegistry
from src.agent.runtime import AgentRuntime
from src.agent.review import ReviewPanel
from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event


def test_matrix_loads_from_yaml(tmp_path):
    """config/permissions.yaml 加载 — 关键角色 present。"""
    m = PermissionMatrix()
    for role in ("main", "planner", "memory_manager", "research", "coding",
                 "experiment", "archiver", "sub_research"):
        assert role in m._rows, f"缺少 {role} 权限行"


def test_main_can_spawn_all():
    m = PermissionMatrix()
    for tpl in ("planner", "memory_manager", "research", "coding", "experiment"):
        assert m.can_spawn("main", tpl)


def test_management_spawn_subset():
    """管理层只能 spawn ⊆ 自己的 worker (39 / 委托子集)。"""
    m = PermissionMatrix()
    assert m.can_spawn("research", "sub_research")      # research → 子调研
    assert not m.can_spawn("research", "coding")        # 超权限 → 拒绝
    assert not m.can_spawn("planner", "coding")         # planner 无 spawn
    assert not m.can_spawn("memory_manager", "coding")  # mem_mgr 只能 archiver
    assert m.can_spawn("memory_manager", "archiver")


def test_worker_cannot_spawn():
    m = PermissionMatrix()
    assert not m.can_spawn("coding", "coding")


def test_scheduler_rejects_unauthorized_spawn(tmp_path):
    """Scheduler 强制: 超权限 TASK_CREATED → 不 spawn + ack failed (MA4/MA5 系统级)。"""
    bus = SQLiteEventBus(tmp_path / "bus.db")
    registry = AgentRegistry(db_path=tmp_path / "reg.db", checkpoint_root=tmp_path / "ckpt")
    runtime = AgentRuntime(bus, registry, ReviewPanel(registry, bus))
    # 注册一个 research 管理层 (manager=main, worker 池)
    from src.agent.models import AgentPool, AgentStatus

    research = registry.spawn_worker("research", "调研员", manager_id="main")
    registry.transition(research.id, AgentStatus.READY)

    # research 尝试 spawn coding (超权限) → 拒绝 + 回传 main (42 P1-3)
    bus.publish(make_event("TASK_CREATED", research.id, {
        "task_id": "t1", "title": "越权任务",
        "assignee_template": "coding", "agent_id": research.id}))
    runtime.step()  # 消费 TASK_CREATED（spawn 被拒 → ack failed）
    workers = [a for a in registry.list_agents(pool=AgentPool.WORKER) if a.id != research.id]
    assert workers == []  # coding 未被 spawn（越权拒绝）

    escalated = [e for e in bus.consume("main", capabilities=set())
                 if e.type == "TASK_ESCALATED"]
    assert escalated, "越权需求应回传 main (TASK_ESCALATED)"
    assert escalated[0].payload["template"] == "coding"
    assert escalated[0].payload["from_agent"] == research.id

    # research 尝试 spawn sub_research (⊆ 自己) → 允许
    bus.publish(make_event("TASK_CREATED", research.id, {
        "task_id": "t2", "title": "授权任务",
        "assignee_template": "sub_research", "agent_id": research.id}))
    runtime.step()
    spawned = [a for a in registry.list_agents() if a.manager_id == research.id]
    assert any(a.template_id == "sub_research" for a in spawned)


def test_direct_use_hard_constraint_enforced(tmp_path, monkeypatch):
    """42 P1-4 (39 ): main 硬约束 — 非白名单能力直接用被系统拒绝, 不靠 prompt 自觉。"""
    import urllib.request, urllib.error
    from src.server.api_server import APIHandler
    from http.server import ThreadingHTTPServer
    import threading

    # P1 (2026-08-06): 隔离到 tmp_path — 曾写生产 state/ + 耦合生产 registry/token。
    #   第三次核查: monkeypatch PROJECT_ROOT 不影响 AGENT_TOKEN_FILE (import 时常量已固化),
    #   且 _authenticate→resolve_identity 读 agent_tokens.json (per-agent), 非 agent_token.txt。
    #   修复: 直接 stub _authenticate 注入测试 token 身份, 绕过文件路径依赖。
    monkeypatch.setattr("src.server.api_server.PROJECT_ROOT", tmp_path,
                        raising=False)
    import src.server.api_server as api_mod
    _real_authenticate = api_mod._authenticate
    def _test_authenticate(headers):
        token = headers.get("X-Agent-Token")
        if token == "tmp_test_token_42":
            return "main"
        return None
    monkeypatch.setattr("src.server.api_server._authenticate", _test_authenticate)
    TOKEN = "tmp_test_token_42"
    # 残留修 (2026-08-06): 隔离 registry — get_agent_registry() 曾读生产 state/agent_registry.db
    #   (断言耦合生产数据), 且 register_core → issue_token 写生产 agent_tokens.json。
    #   全部改 tmp: tokens 文件 → tmp, registry db/checkpoint → tmp, 预注册 main/research。
    import src.agent.tokens as _tokens
    monkeypatch.setattr(_tokens, "AGENT_TOKENS_FILE", tmp_path / "state" / "agent_tokens.json")
    monkeypatch.setattr(_tokens, "_cache", None)  # 防其他测试缓存了生产 token
    from src.agent.registry import AgentRegistry
    _reg = AgentRegistry(db_path=tmp_path / "r.db", checkpoint_root=tmp_path / "ckpt")
    _reg.register_core("main", "主协调", manager_id="main")     # main 属 Static Core 池
    _reg.spawn_worker("research", "研究员", manager_id="main")  # research 属 Worker 池
    monkeypatch.setattr("src.server.api_server.get_agent_registry", lambda: _reg)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), APIHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def post(p, b, with_token=True):
        headers = {"Content-Type": "application/json"}
        if with_token:
            headers["X-Agent-Token"] = TOKEN
        req = urllib.request.Request(base + p, data=json.dumps(b).encode(),
                                     headers=headers, method="POST")
        try:
            r = urllib.request.urlopen(req, timeout=10)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def get(p):
        return json.loads(urllib.request.urlopen(base + p, timeout=10).read())

    try:
        # 42 R2: 无 token → 401 (防外部冒充)
        s_auth, _ = post("/api/tools/execute", {"tool": "doc_read"}, with_token=False)
        assert s_auth == 401, f"无 token 应 401: {s_auth}"
        # 真实 agent id 从 /api/agent/list 取 (main_1 / research_1, 42 R2 系统绑定)
        agents = (get("/api/agent/list").get("agents") or [])
        main_id = next((a["id"] for a in agents if a["template_id"] == "main"), None)
        research_id = next((a["id"] for a in agents if a["template_id"] == "research"), None)
        assert main_id and research_id, f"缺 main/research agent: {agents[:3]}"
        # 42 R2: 身份从 registry 派生 — 不存在的 caller_agent → 403
        s0, _ = post("/api/tools/execute", {"tool": "doc_read", "caller_agent": "ghost_agent"})
        assert s0 == 403, "不存在的 caller_agent 应 403"
        # main 直接用 paper (不在白名单) → 403
        s1, r1 = post("/api/tools/execute", {"tool": "paper", "caller_agent": main_id})
        assert s1 == 403, f"main 直接用 paper 应 403: {s1} {r1}"
        # research 直接用 paper (在白名单) → 放行 (可能 200/400, 但非 403)
        s2, _ = post("/api/tools/execute", {"tool": "paper", "caller_agent": research_id})
        assert s2 != 403, "research 用 paper 不应 403"
        # main 用只读工具 → 放行
        s3, _ = post("/api/tools/execute", {"tool": "doc_read", "caller_agent": main_id})
        assert s3 != 403, "main 用只读工具不应 403"
    finally:
        srv.shutdown()


def test_ma10_templates_loaded(tmp_path):
    """MA10: archiver/sub_research 模板从 config/agent_templates.yaml 加载。"""
    registry = AgentRegistry(db_path=tmp_path / "reg.db")
    assert "archiver" in registry.templates
    assert "sub_research" in registry.templates
    assert registry.templates["archiver"].pool.value == "worker"
