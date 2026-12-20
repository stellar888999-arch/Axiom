"""API 缺失端点 — 38 C1 测试 (/api/memory/search + /api/task/create 曾 404)"""
import json
import shutil
import sys
import tempfile
import threading
from http.server import HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.server.api_server import APIHandler


def _start_server():
    server = HTTPServer(("127.0.0.1", 0), APIHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _get(url):
    import urllib.request
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read().decode())


def _post(url, body):
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode())


def test_memory_search_endpoint(tmp_path, monkeypatch):
    """/api/memory/search?q= 返回结果 (P3: 注入 tmp memory + 预写一条 — 曾读真实
    memory/, 结果依赖生产数据状态, memory 空则只验到空 list 弱断言)。"""
    from src.server.api_server import MemoryAdapter
    # 预写一条含 "agent" 的记忆到 tmp → 强断言命中, 不碰生产 memory/
    entry = {"id": "m1", "title": "调度", "content": "agent 调度策略是系统核心", "level": 1}
    (tmp_path / "m1.json").write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(APIHandler, "memory", MemoryAdapter(base_dir=tmp_path))
    server, base = _start_server()
    try:
        data = _get(f"{base}/api/memory/search?q=agent")
        assert "query" in data and "results" in data, data
        assert isinstance(data["results"], list)
        assert data["query"] == "agent"
        assert len(data["results"]) == 1  # 命中预写记忆 (强断言)
        assert data["results"][0]["id"] == "m1"
    finally:
        server.shutdown(); server.server_close()


def test_memory_search_requires_q():
    server, base = _start_server()
    try:
        import urllib.request, urllib.error
        try:
            _get(f"{base}/api/memory/search")
            assert False, "应 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        server.shutdown(); server.server_close()


def _isolate_settings(monkeypatch, tmp_path):
    """H14: 让 server 的 SettingsAdapter 读写 tmp_path/settings.json — 不碰生产 memory/settings.json。

    APIHandler.settings 是**类属性单例** (api_server.py:1064, import 时实例化, 生产路径)。
    patch SettingsAdapter.__init__ 不影响已建实例 → 直接替换类属性指向 tmp_path 实例。
    """
    from src.server.api_server import APIHandler, SettingsAdapter
    s = SettingsAdapter()
    s.settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(APIHandler, "settings", s)


def _snapshot_settings(tmp_path):
    p = tmp_path / "settings.json"
    return p.read_bytes() if p.exists() else None


def _restore_settings(tmp_path, data):
    p = tmp_path / "settings.json"
    if data is None:
        if p.exists():
            p.unlink()
    else:
        p.write_bytes(data)


def test_settings_get_defaults(tmp_path, monkeypatch):
    """/api/settings GET 无文件 → 默认外观设置 (结构完整, 不返回空 dict)"""
    _isolate_settings(monkeypatch, tmp_path)  # H14: 隔离到 tmp_path
    snap = _snapshot_settings(tmp_path)
    p = tmp_path / "settings.json"
    had_file = p.exists()
    if had_file:
        p.unlink()  # 模拟全新安装（无 settings.json）
    server, base = _start_server()
    try:
        data = _get(f"{base}/api/settings")
        assert "appearance" in data, data
        assert data["appearance"]["accent"] == "#00d992"
        assert data["appearance"]["glassOpacity"] == 1.0
    finally:
        server.shutdown(); server.server_close()
        _restore_settings(tmp_path, snap)


def test_settings_post_merge(tmp_path, monkeypatch):
    """/api/settings POST → 合并保存: 只更新提供的键, 已有值保留。

    回归修复 (2026-08-04): 曾每次 save 从默认值起步 → 改 opacity 丢 wallpaper。
    """
    _isolate_settings(monkeypatch, tmp_path)  # H14: 隔离到 tmp_path
    snap = _snapshot_settings(tmp_path)
    server, base = _start_server()
    try:
        # 先设 wallpaper
        saved = _post(f"{base}/api/settings", {"appearance": {"wallpaper": "file:///x.jpg"}})
        assert saved["appearance"]["wallpaper"] == "file:///x.jpg"
        # 再改 accent — wallpaper 必须保留（修复的回归场景）
        saved2 = _post(f"{base}/api/settings", {"appearance": {"accent": "#3366ff"}})
        assert saved2["appearance"]["accent"] == "#3366ff"
        assert saved2["appearance"]["wallpaper"] == "file:///x.jpg"  # 未提供的键保留
        assert "glassOpacity" in saved2["appearance"]                 # 结构完整

        # 重启读取持久化（两次保存都落盘）
        data = _get(f"{base}/api/settings")
        assert data["appearance"]["accent"] == "#3366ff"
        assert data["appearance"]["wallpaper"] == "file:///x.jpg"
    finally:
        server.shutdown(); server.server_close()
        _restore_settings(tmp_path, snap)


def test_wallpaper_endpoint_serves_image():
    """/api/wallpaper?path= 服务本地图片 (38 W1)"""
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    server, base = _start_server()
    try:
        img = Path(tmp) / "bg.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
        import urllib.request
        with urllib.request.urlopen(f"{base}/api/wallpaper?path={img}") as r:
            body = r.read()
            assert body[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic
            assert r.headers["Content-Type"].startswith("image/")
            # C2: 不再全局 '*' — 无 Origin (同源) → 本地默认; 远端 origin 不授权
            assert r.headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1"
    finally:
        server.shutdown(); server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_wallpaper_endpoint_non_image_rejected():
    """C3: wallpaper 只允许图片扩展名 — .env / tokens 等任意文件读取被拒 (400)。"""
    import tempfile, shutil, urllib.request, urllib.error
    tmp = tempfile.mkdtemp()
    server, base = _start_server()
    try:
        leak = Path(tmp) / "agent_tokens.json"
        leak.write_text('{"main": "SECRET"}', encoding="utf-8")
        try:
            urllib.request.urlopen(f"{base}/api/wallpaper?path={leak}")
            assert False, "非图片文件应 400 (C3)"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        server.shutdown(); server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_projects_ingest_blocks_remote_origin():
    """C8 (2026-08-13 更新): /api/projects/ingest 挡远端 Origin (曾任意目录导入系统 memory)。


      本地/Electron 放行 (前端无需 token 管道), 仍挡远端网页 (C8 初衷)。
    """
    server, base = _start_server()
    try:
        import urllib.request, urllib.error
        # 本地请求 (无 Origin) → 放行 (不应 401/403)
        req = urllib.request.Request(
            f"{base}/api/projects/ingest",
            data=json.dumps({"path": "C:/"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req)
        except urllib.error.HTTPError as e:
            # 本地请求应放行 (CSRF guard 只挡远端); 4xx 来自 path 校验而非鉴权
            assert e.code in (400, 422), f"本地 ingest 应放行到路径校验, 得到 {e.code}"
        # 恶意远端 Origin → 403 (CSRF 防护)
        req2 = urllib.request.Request(
            f"{base}/api/projects/ingest",
            data=json.dumps({"path": "C:/"}).encode(),
            headers={"Content-Type": "application/json",
                     "Origin": "http://evil.com"}, method="POST")
        try:
            urllib.request.urlopen(req2)
            assert False, "远端 Origin ingest 应 403 (CSRF)"
        except urllib.error.HTTPError as e:
            assert e.code == 403
    finally:
        server.shutdown(); server.server_close()


def test_projects_ingest_passes_parent(monkeypatch, tmp_path):
    """ 2026-08-10 用户反馈: ingest 端点曾不读 body.parent → 无法声明父子继承 (I-1)。

    API 层透传: body.parent → ProjectIngest.add(parent=...)。用假 ProjectIngest
    拦截 (handler 运行时 from-import, monkeypatch 模块类即生效), 验证 parent 到达。
    """
    import src.server.api_server as api
    from src.server import project_ingest as pi_mod
    captured = {}

    class _FakeIngest:
        def __init__(self, *a, **kw):
            pass
        def add(self, project_path, name=None, parent=None, parents=None):
            captured["path"] = str(project_path)
            captured["parent"] = parent
            return {"ok": True, "project": {"name": name or "x",
                                            "parents": [parent] if parent else []},
                    "steps": {}}

    monkeypatch.setattr(api, "_authenticate", lambda headers: "main")
    monkeypatch.setattr(pi_mod, "ProjectIngest", _FakeIngest)
    # handler 运行时 `from src.server.project_ingest import ProjectIngest` 从 pi_mod 取类 —
    # 模块类替换后 do_POST 内局部导入即拿到 _FakeIngest (无需 setattr api) 。
    # 直接构造 handler (不走真实 HTTP, 同 test_api_server_v2._handler 模式)
    import io
    from src.server.api_server import APIHandler
    body = json.dumps({"path": str(tmp_path), "parent": "parent_proj"},
                      ensure_ascii=False).encode()
    h = APIHandler.__new__(APIHandler)
    h.command = "POST"
    h.path = "/api/projects/ingest"
    h.requestline = "POST /api/projects/ingest HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.protocol_version = "HTTP/1.1"
    h.headers = {"Content-Length": str(len(body)),
                 "Content-Type": "application/json",
                 "X-Agent-Token": "test-token"}
    h.rfile = io.BytesIO(body)
    h.wfile = io.BytesIO()
    h.server = None
    h.do_POST()
    # 断言 parent 被透传到 add
    assert captured.get("parent") == "parent_proj", f"parent 未透传: {captured}"


def test_wallpaper_endpoint_invalid_path():
    """/api/wallpaper 无效路径 → 404"""
    server, base = _start_server()
    try:
        import urllib.request, urllib.error
        try:
            _get(f"{base}/api/wallpaper?path=C:/nonexistent/x.png")
            assert False, "应 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        server.shutdown(); server.server_close()


def test_task_create_endpoint():
    """/api/task/create 曾 404 → 现在创建任务并出现在 list (临时 project 防污染)"""
    server, base = _start_server()
    tmp = tempfile.mkdtemp()
    try:
        project = tmp  # TaskAdapter: Path(project)/tasks/tasks.json
        created = _post(f"{base}/api/task/create", {
            "title": "API 测试任务", "description": "desc", "project": project, "priority": "P1",
        })
        assert created.get("ok"), created
        task_id = created["id"]

        tasks = _get(f"{base}/api/task/list?project={project}")
        assert any(t.get("id") == task_id for t in tasks), tasks
    finally:
        server.shutdown(); server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in tests:
        try:
            fn(); print(f"  ✅ {fn.__name__}"); passed += 1
        except Exception as e:
            print(f"  ❌ {fn.__name__}: {e}"); traceback.print_exc(); failed += 1
    print(f"\n{'🏆' if failed == 0 else '⚠️'}  APIEndpoints: {passed}/{passed + failed}")
    sys.exit(failed)


# ═══════════════════════════════════════════════════════
# B5 (2026-08-06): /api/agent/list 默认隐藏 terminated + DELETE /api/agent/<id>
# ═══════════════════════════════════════════════════════

def test_agent_list_hides_terminated_by_default(tmp_path, monkeypatch):
    """默认不返回 TERMINATED 死 agent; ?include_terminated=1 显式带回 (不碰生产 DB)。"""
    from src.agent.registry import AgentRegistry
    from src.agent.models import AgentStatus
    import src.server.api_server as api

    reg = AgentRegistry(db_path=tmp_path / "r.db", checkpoint_root=tmp_path / "ckpt")
    dead = reg.spawn_worker("research", "dead")
    reg.transition(dead.id, AgentStatus.TERMINATED)
    alive = reg.spawn_worker("coding", "alive")
    reg.transition(alive.id, AgentStatus.READY)
    monkeypatch.setattr(api, "get_agent_registry", lambda: reg)

    server, base = _start_server()
    try:
        data = _get(f"{base}/api/agent/list")
        ids = {a["id"] for a in data["agents"]}
        assert alive.id in ids
        assert dead.id not in ids

        data2 = _get(f"{base}/api/agent/list?include_terminated=1")
        ids2 = {a["id"] for a in data2["agents"]}
        assert dead.id in ids2
    finally:
        server.shutdown(); server.server_close()


def test_delete_agent_endpoint_auth_and_deletion(tmp_path, monkeypatch):
    """DELETE /api/agent/<id>: 无 token 401 / main 权限删除 / 未终止 409 / 已删 404。"""
    import urllib.request
    import urllib.error
    import pytest
    from src.agent.registry import AgentRegistry
    from src.agent.models import AgentStatus
    import src.server.api_server as api

    reg = AgentRegistry(db_path=tmp_path / "r.db", checkpoint_root=tmp_path / "ckpt")
    dead = reg.spawn_worker("research", "dead")
    reg.transition(dead.id, AgentStatus.TERMINATED)
    live = reg.spawn_worker("coding", "live")
    reg.transition(live.id, AgentStatus.READY)
    monkeypatch.setattr(api, "get_agent_registry", lambda: reg)
    monkeypatch.setattr(api, "_authenticate", lambda headers: "main")  # 测试环境直接视为 main

    server, base = _start_server()
    try:
        # 未授权路径: 用不匹配身份 → 403 (manager 不是 caller)
        monkeypatch.setattr(api, "_authenticate", lambda headers: "other_agent")
        req = urllib.request.Request(f"{base}/api/agent/{dead.id}", method="DELETE",
                                     headers={"X-Agent-Token": "x"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req)
        assert ei.value.code == 403

        # main 身份 → 删除成功
        monkeypatch.setattr(api, "_authenticate", lambda headers: "main")
        req = urllib.request.Request(f"{base}/api/agent/{dead.id}", method="DELETE",
                                     headers={"X-Agent-Token": "x"})
        with urllib.request.urlopen(req) as r:
            data = json.loads(r.read().decode())
        assert data["ok"] is True and data["deleted"] is True
        assert reg.get(dead.id) is None

        # 未终止 agent → 409
        req = urllib.request.Request(f"{base}/api/agent/{live.id}", method="DELETE",
                                     headers={"X-Agent-Token": "x"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req)
        assert ei.value.code == 409

        # 已删再删 → 404
        req = urllib.request.Request(f"{base}/api/agent/{dead.id}", method="DELETE",
                                     headers={"X-Agent-Token": "x"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req)
        assert ei.value.code == 404
    finally:
        server.shutdown(); server.server_close()


# ═══════════════════════════════════════════════════════
# B4 (2026-08-06): /api/auth/main-token — web 前端取 main 凭据兜底

#   main 身份 → 冒充 main 调特权端点。现必须带 X-Admin-Key, 否则 403。
# ═══════════════════════════════════════════════════════

def test_auth_main_token_requires_admin_key(tmp_path, monkeypatch):
    """ 2026-08-14: 无 X-Admin-Key → 403 (曾本地请求直接发 root token)。"""
    import urllib.error
    import urllib.request
    import src.agent.tokens as tok
    import src.server.api_server as api
    monkeypatch.setattr(tok, "main_token", lambda: "test-main-token")
    monkeypatch.setattr(api, "_get_admin_key", lambda: "test-admin-key")

    def get_with(headers=None):
        req = urllib.request.Request(f"{base}/api/auth/main-token",
                                     headers=headers or {}, method="GET")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    server, base = _start_server()
    try:
        # 无 key → 403
        status, data = get_with()
        assert status == 403
        assert "Admin-Key" in str(data.get("error", ""))
        # 错 key → 403
        status, data = get_with({"X-Admin-Key": "wrong"})
        assert status == 403
        # 正确 key → 200 + token
        status, data = get_with({"X-Admin-Key": "test-admin-key"})
        assert status == 200
        assert data.get("token") == "test-main-token"
    finally:
        server.shutdown(); server.server_close()
