"""
②b (2026-08-15) 去 OpenCode 化: /api/v2/sessions 会话列表 + DELETE 端点测试。

数据源 = state/sessions/*.json (持久 session, 54 §A) + AgentRegistry。
覆盖:
  GET  /api/v2/sessions          — 列表 (标题/mtime 排序/registry 元数据)
  GET  /api/v2/sessions?project= — 项目过滤
  DELETE /api/v2/sessions/<id>   — 删除会话文件 (404/400 分支)
  边界 — .tmp/.bak 排除 / 旧格式文件名 (main_1) 还原 / 空目录
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.server import api_server
from src.server.api_server import APIHandler


def _handler(method: str, path: str, body: dict | None = None):
    raw = b"" if body is None else json.dumps(body).encode("utf-8")
    h = APIHandler.__new__(APIHandler)
    h.command = method
    h.path = path
    h.requestline = f"{method} {path} HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.protocol_version = "HTTP/1.1"
    h.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
    h.rfile = io.BytesIO(raw)
    h.wfile = io.BytesIO()
    h.server = None
    return h


def _json(wfile: io.BytesIO):
    data = wfile.getvalue()
    idx = data.find(b"\r\n\r\n")
    return json.loads(data[idx + 4:].decode("utf-8"))


class FakeAgent:
    def __init__(self, aid, template="coding", status="ready", project=""):
        self.id = aid
        self.manager_id = "main"
        self.template_id = template
        self.name = aid
        self.status = SimpleNamespace(value=status)
        self.project = project


class FakeRegistry:
    def __init__(self, agents):
        self._agents = agents

    def reload(self, skip_tokens: bool = False):
        pass

    def list_agents(self):
        return self._agents

    def get(self, aid):
        return next((a for a in self._agents if a.id == aid), None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """PROJECT_ROOT → tmp_path; get_agent_registry → FakeRegistry。"""
    root = tmp_path / "proj"
    (root / "state" / "sessions").mkdir(parents=True)
    monkeypatch.setattr(api_server, "PROJECT_ROOT", root)
    monkeypatch.setattr(api_server, "get_agent_registry",
                        lambda: FakeRegistry([FakeAgent("coding:g"),
                                              FakeAgent("main@ExampleProject", template="main",
                                                        project="ExampleProject")]))
    return root


def _write_session(root: Path, agent_id: str, messages, mtime=None):
    fname = agent_id.replace(":", "_") + ".json"
    p = root / "state" / "sessions" / fname
    p.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    if mtime:
        import os
        os.utime(p, (mtime, mtime))
    return p


class TestListSessions:
    def test_lists_sessions_with_title_and_meta(self, env):
        _write_session(env, "coding:g", [
            {"role": "user", "content": "[任务派发 from main@ExampleProject] 写第 1 章"},
            {"role": "assistant", "content": "好的"},
        ], mtime=1_000_000_000)
        _write_session(env, "main@ExampleProject", [
            {"role": "user", "content": "帮我看看ExampleProject进度"},
        ], mtime=2_000_000_000)
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        ids = [s["id"] for s in body["sessions"]]
        assert ids == ["main@ExampleProject", "coding:g"]  # mtime 降序 (后写在前)
        coding = next(s for s in body["sessions"] if s["id"] == "coding:g")
        assert coding["title"] == "写第 1 章"  # "[任务派发 …]" 前缀剥除
        assert coding["project"] == ""
        assert coding["template"] == "coding"
        assert coding["status"] == "ready"
        assert coding["message_count"] == 2
        assert coding["updated_at"]
        main = next(s for s in body["sessions"] if s["id"] == "main@ExampleProject")
        assert main["project"] == "ExampleProject"
        assert main["title"] == "帮我看看ExampleProject进度"

    def test_title_truncated_and_wrapped(self, env):
        long = "长" * 200
        _write_session(env, "coding:g", [{"role": "user", "content": long}])
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        title = body["sessions"][0]["title"]
        assert title.endswith("…") and len(title) == 81

    def test_skips_tmp_and_bak(self, env):
        _write_session(env, "coding:g", [{"role": "user", "content": "x"}])
        (env / "state" / "sessions" / "coding_g.json.tmp").write_text("[]")
        (env / "state" / "sessions" / "coding_g.json.bak").write_text("[]")
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        assert len(body["sessions"]) == 1

    def test_project_filter(self, env):
        _write_session(env, "coding:g", [{"role": "user", "content": "x"}])
        _write_session(env, "main@ExampleProject", [{"role": "user", "content": "y"}])
        h = _handler("GET", "/api/v2/sessions?project=ExampleProject")
        h.do_GET()
        body = _json(h.wfile)
        assert [s["id"] for s in body["sessions"]] == ["main@ExampleProject"]

    def test_empty_dir(self, env):
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        assert body == {"sessions": []}

    def test_filters_legacy_terminated_empty(self, env, monkeypatch):
        """2026-08-15 用户实测: hub 混入旧格式/terminated/空会话 → 过滤。"""
        # terminated 实例 (registry 有, status=terminated)
        monkeypatch.setattr(
            api_server, "get_agent_registry",
            lambda: FakeRegistry([
                FakeAgent("coding:g"),
                FakeAgent("main@ExampleProject", template="main", project="ExampleProject"),
                FakeAgent("main@DemoArm-2", template="main", status="terminated"),
            ]))
        _write_session(env, "main@DemoArm-2", [{"role": "user", "content": "x"}])
        # 旧格式残留 (registry 不认识的 main_1)
        (env / "state" / "sessions" / "main_1.json").write_text(
            json.dumps([{"role": "user", "content": "你好"}]), encoding="utf-8")
        # 空会话 (0 条消息)
        (env / "state" / "sessions" / "memory-manager@ExamplePaper.json").write_text(
            "[]", encoding="utf-8")
        # 正常 agent 会话
        _write_session(env, "coding:g", [{"role": "user", "content": "任务"}])
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        ids = [s["id"] for s in body["sessions"]]
        assert ids == ["coding:g"]
        assert "main_1" not in ids
        assert "main@DemoArm-2" not in ids
        assert "memory-manager@ExamplePaper" not in ids

    def test_legacy_filename_filtered_out_when_registry_ok(self, env):
        """旧格式 id (main_1) registry 不认 (template='') → 列表过滤 (hub 不要残留)。"""
        (env / "state" / "sessions" / "main_1.json").write_text(
            json.dumps([{"role": "user", "content": "hi"}]), encoding="utf-8")
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        assert body == {"sessions": []}

    def test_registry_unavailable_falls_back(self, env, monkeypatch):
        def boom():
            raise RuntimeError("registry down")
        monkeypatch.setattr(api_server, "get_agent_registry", boom)
        _write_session(env, "coding:g", [{"role": "user", "content": "x"}])
        h = _handler("GET", "/api/v2/sessions")
        h.do_GET()
        body = _json(h.wfile)
        assert body["sessions"][0]["id"] == "coding:g"
        assert body["sessions"][0]["project"] == ""


class TestPathEndpoint:
    def test_path_home_and_root(self, env):
        h = _handler("GET", "/api/v2/path")
        h.do_GET()
        body = _json(h.wfile)
        assert body["home"]  # 真实用户 home (普通对话命名空间)
        assert body["cwd"]
        assert body["root"]  # src.paths.PROJECT_ROOT (独立于 monkeypatch)


class TestHealthProbeAliases:
    def test_global_health_no_healthy_flag(self, env):
        """/global/health 不含 healthy:true → detectServerProtocol 不判 v1。"""
        h = _handler("GET", "/global/health")
        h.do_GET()
        body = _json(h.wfile)
        assert body["ok"] is True
        assert "healthy" not in body

    def test_api_health_has_healthy_and_pid(self, env):
        """/api/health: healthy:true (HealthGetOutput) + 数字 pid → 判 v2。"""
        h = _handler("GET", "/api/health")
        h.do_GET()
        body = _json(h.wfile)
        assert body["healthy"] is True
        assert isinstance(body["pid"], int)
        assert body["version"]


class TestNormalizeProject:
    """②b 2026-08-15 用户实测「工作区不回复」: 项目路径分隔符归一。"""

    def test_forward_slash_to_native_on_windows(self):
        import os
        from src.server.api_server import _normalize_project
        out = _normalize_project("D:/C盘/Users/demo/Desktop/ExampleProject")
        if os.sep == "\\":
            assert out == r"D:\C盘\Users\demo\Desktop\ExampleProject"
        else:
            assert out == "D:/C盘/Users/demo/Desktop/ExampleProject"

    def test_native_unchanged_and_empty(self):
        import os
        from src.server.api_server import _normalize_project
        assert _normalize_project("") == ""
        native = r"D:\C盘\x" if os.sep == "\\" else "D:/C盘/x"
        assert _normalize_project(native) == native


class TestFsRead:
    """②b 去 OpenCode 化: /api/fs/read 前端文件视图读文件。


    (UTF-8 BOM / UTF-16 / GBK / Big5) — 曾一律 read_text → 二进制乱码 +
    GBK 文件显示 �。
    """

    def test_read_text_file(self, env):
        p = env / "note.md"
        p.write_text("hello 世界", encoding="utf-8")
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["content"] == "hello 世界"
        assert body["type"] == "text"
        assert body["encoding"] == "utf-8"
        assert body["size"] == len("hello 世界".encode("utf-8"))

    def test_read_gbk_text_file(self, env):
        """GBK (中文 Windows 老文件) → 正常解码, 不再乱码成 �。"""
        p = env / "old_cn.txt"
        p.write_bytes("中文GBK内容".encode("gbk"))
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "text"
        assert body["encoding"] == "gbk"
        assert body["content"] == "中文GBK内容"

    def test_read_utf16_bom_file(self, env):
        """UTF-16 BOM → 按 UTF-16 解码 (曾含 \x00 被误判二进制 → hex dump)。"""
        import codecs
        p = env / "wide.txt"
        p.write_bytes(codecs.BOM_UTF16_LE + "UTF16文本".encode("utf-16-le"))
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "text"
        assert body["encoding"] == "utf-16"
        assert body["content"] == "UTF16文本"

    def test_read_utf8_bom_file(self, env):
        """UTF-8 BOM → utf-8-sig, 不带 \ufeff 垃圾字符。"""
        import codecs
        p = env / "bom.txt"
        p.write_bytes(codecs.BOM_UTF8 + "带BOM".encode("utf-8"))
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "text"
        assert body["content"] == "带BOM"

    def test_read_binary_file_base64(self, env):
        """二进制 (含 NUL) → type=binary + base64 + mimeType (前端查看器用)。"""
        import base64 as b64
        p = env / "pic.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x01\x02\xff" * 10)
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "binary"
        assert body["encoding"] == "base64"
        assert body["mimeType"] == "image/png"
        raw = b64.b64decode(body["content"])
        assert raw[:4] == b"\x89PNG"

    def test_missing_path_400(self, env):
        h = _handler("GET", "/api/fs/read")
        h.do_GET()
        body = _json(h.wfile)
        assert "error" in body

    def test_not_found_404(self, env):
        h = _handler("GET", "/api/fs/read?path=" + str(env / "nope.txt").replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert "error" in body

    def test_read_large_text_truncated(self, env):
        """ 2026-08-15 (用户实测「文件过大报错」): >8MB 不再 413 —
        截断头部 1MB + totalSize (对齐旧 OpenCode  截断提示)。"""
        p = env / "big.log"
        p.write_bytes(b"line data, " * (900 * 1024))  # ~9.9MB 文本
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "text"
        assert body["truncated"] is True
        assert body["totalSize"] > 8 * 1024 * 1024
        assert len(body["content"]) <= 1024 * 1024 + 10

    def test_read_large_binary_truncated(self, env):
        """大二进制 (>8MB) → 截断头部 2MB base64 + totalSize, 不再 413。"""
        import base64 as b64
        p = env / "big.bin"
        p.write_bytes(b"\x00\x01\x02" * (3 * 1024 * 1024))  # 9MB 含 NUL → 二进制
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "binary"
        assert body["encoding"] == "base64"
        assert body["truncated"] is True
        assert body["totalSize"] > 8 * 1024 * 1024
        raw = b64.b64decode(body["content"])
        assert len(raw) <= 2 * 1024 * 1024 + 10


class TestFsReadDoc:
    """ 2026-08-15 (用户: "doc 也要支持"): 老 Word .doc (OLE) 后端提取正文。

    FIB fcMin/fcMac (WordDocument 流偏移 0x18/0x1C) → UTF-16LE 正文;
    提取失败 (非 OLE/加密/复杂) → None → /api/fs/read 走二进制兜底。
    """

    def test_extract_doc_text_fib_parse(self, monkeypatch):
        """FIB 定位 + UTF-16LE 解码 (fake olefile 注入, 免真实 .doc fixture)。"""
        import struct
        import sys
        import types
        from src.server.api_server import _extract_doc_text
        text = "Hello 老Word文档"
        text_bytes = text.encode("utf-16-le")
        fc_min, fc_mac = 0x20, 0x20 + len(text_bytes)
        # WordDocument 流: 0x20 字节 fibBase (fcMin@0x18, fcMac@0x1C) + 正文
        stream = bytearray(b"\x00" * fc_mac)
        stream[0x18:0x1C] = struct.pack("<I", fc_min)
        stream[0x1C:0x20] = struct.pack("<I", fc_mac)
        stream[fc_min:fc_mac] = text_bytes

        class FakeStream:
            def read(self):
                return bytes(stream)

        class FakeOle:
            def exists(self, name):
                return name == "WordDocument"

            def openstream(self, name):
                return FakeStream()

            def close(self):
                pass

        fake = types.ModuleType("olefile")
        fake.isOleFile = lambda p: True
        fake.OleFileIO = lambda p: FakeOle()
        monkeypatch.setitem(sys.modules, "olefile", fake)
        out = _extract_doc_text(Path("fake.doc"))
        assert out == text

    def test_non_ole_doc_returns_none(self):
        """非 OLE 文件 → None (调用方走兜底)。"""
        from src.server.api_server import _extract_doc_text
        assert _extract_doc_text(Path(__file__)) is None

    def test_fs_read_doc_binary_fallback(self, env):
        """.doc 提取失败 + 内容是二进制 → type=binary 兜底 (hex dump), 不崩。"""
        p = env / "bin.doc"
        p.write_bytes(b"\x00\x01\x02\x03" * 20)  # 非 OLE + 含 NUL → 二进制
        h = _handler("GET", "/api/fs/read?path=" + str(p).replace("\\", "%5C").replace(":", "%3A"))
        h.do_GET()
        body = _json(h.wfile)
        assert body["type"] == "binary"
        assert body["encoding"] == "base64"


class TestPtyRest:
    """②b 去 OpenCode 化: 终端 PTY 会话 REST (桥直连 shell)。"""

    def test_create_and_remove(self, env):
        h = _handler("POST", "/api/pty", body={"title": "t1", "cwd": str(env)})
        h.do_POST()
        body = _json(h.wfile)
        assert body["id"]
        assert body["title"] == "t1"
        sid = body["id"]
        h2 = _handler("POST", f"/api/pty/{sid}/remove")
        h2.do_POST()
        assert _json(h2.wfile) == {"ok": True}
        # 幂等: 再删也 ok
        h3 = _handler("POST", f"/api/pty/{sid}/remove")
        h3.do_POST()
        assert _json(h3.wfile) == {"ok": True}


class TestDeleteSession:
    def test_delete_removes_file(self, env):
        p = _write_session(env, "coding:g", [{"role": "user", "content": "x"}])
        h = _handler("POST", "/api/v2/sessions/coding%3Ag")
        h.do_POST()
        body = _json(h.wfile)
        assert body == {"ok": True, "id": "coding:g"}
        assert not p.exists()

    def test_delete_missing_404(self, env):
        h = _handler("POST", "/api/v2/sessions/coding%3Ag")
        h.do_POST()
        body = _json(h.wfile)
        assert "error" in body
        assert b"404" in h.wfile.getvalue() or "404" in str(h.wfile.getvalue())

    def test_delete_also_removes_tmp(self, env):
        p = _write_session(env, "coding:g", [{"role": "user", "content": "x"}])
        (env / "state" / "sessions" / "coding_g.json.tmp").write_text("[]")
        h = _handler("POST", "/api/v2/sessions/coding%3Ag")
        h.do_POST()
        assert not p.exists()
        assert not (env / "state" / "sessions" / "coding_g.json.tmp").exists()
