"""


覆盖:
  AgentIdentity.project + registry 持久化        — agent→项目绑定 (I-5 前提)
  project_scope.readable_roots / own_root / is_within — 继承链 → 路径白名单
  executor._check_project_scope                  — file_read 读父根放行 / 越界拒绝 / file_write 拒父目录
  FileTreeTool 注册 + 列目录                      — 新只读工具 (规范 I-5 含 file_tree)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.agent.permissions import PermissionMatrix
from src.events.sqlite_bus import SQLiteEventBus
from src.interaction.executor import InteractionExecutor
from src.interaction.protocol import StandardEvent
from src.tools.project_scope import readable_roots, own_root, is_within, _norm


# ── AgentIdentity.project + registry 持久化 ────────────────

class TestAgentProjectBinding:
    def test_spawn_worker_with_project(self, tmp_path: Path):
        reg = AgentRegistry(db_path=tmp_path / "agents.db",
                            checkpoint_root=tmp_path / "ckpt")
        w = reg.spawn_worker("coding", "项目代码手", manager_id="main",
                             project="DemoLab-VLA")
        assert w.project == "DemoLab-VLA"
        # 重载后 project 保留 (DB 持久化)
        reg.reload()
        got = reg.get(w.id)
        assert got is not None and got.project == "DemoLab-VLA"

    def test_default_project_empty(self, tmp_path: Path):
        reg = AgentRegistry(db_path=tmp_path / "agents.db",
                            checkpoint_root=tmp_path / "ckpt")
        w = reg.spawn_worker("coding", "框架级代码手", manager_id="main")
        assert w.project == ""


# ── project_scope 继承链白名单 ─────────────────────────────

@pytest.fixture
def ingest_store(tmp_path: Path, monkeypatch):
    """写一个假 ingested.jsonl: 子 C.parent=P, 父 P.parent=G (44 继承链传递)。"""
    from src.server import project_ingest
    store = project_ingest.ProjectIngest(tmp_path)
    store.state_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {"name": "C", "path": str(tmp_path / "proj_c"), "parent": "P"},
        {"name": "P", "path": str(tmp_path / "proj_p"), "parent": "G"},
        {"name": "G", "path": str(tmp_path / "proj_g"), "parent": ""},
    ]
    store.store_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8")
    # 真实目录需存在 (resolve 不检查存在, 但给测试构造)
    for r in records:
        (tmp_path / r["name"].lower().replace("proj", "proj")).mkdir(parents=True, exist_ok=True)
    return store


class TestScopeWhitelist:
    def test_readable_roots_includes_parent_chain(self, monkeypatch, tmp_path):
        # 绕过 ProjectIngest 默认 agent_root — 用 monkeypatch 换 resolve_chain
        from src.tools import project_scope
        chain = [
            {"name": "C", "path": str(tmp_path / "c"), "parent": "P"},
            {"name": "P", "path": str(tmp_path / "p"), "parent": "G"},
            {"name": "G", "path": str(tmp_path / "g"), "parent": ""},
        ]
        monkeypatch.setattr(project_scope, "_resolve_chain",
                            lambda name: chain)
        roots = readable_roots("C")
        assert roots == [str((tmp_path / "c").resolve()),
                         str((tmp_path / "p").resolve()),
                         str((tmp_path / "g").resolve())]

    def test_own_root_is_first(self, monkeypatch, tmp_path):
        from src.tools import project_scope
        chain = [{"name": "C", "path": str(tmp_path / "c"), "parent": ""}]
        monkeypatch.setattr(project_scope, "_resolve_chain", lambda name: chain)
        assert own_root("C") == str((tmp_path / "c").resolve())

    def test_is_within_child_and_parent(self, tmp_path):
        root = str((tmp_path / "proj").resolve())
        assert is_within(str(tmp_path / "proj" / "file.py"), [root])
        assert is_within(str(tmp_path / "proj"), [root])
        assert not is_within(str(tmp_path / "other"), [root])

    def test_is_within_empty_roots_allows(self):
        assert is_within("anything", [])

    def test_is_within_prevents_dotdot_escape(self, tmp_path):
        root = str((tmp_path / "proj").resolve())
        # 词法: /proj/../secret 归一化后 = /secret, 不在 proj 内
        assert not is_within(str(tmp_path / "proj" / ".." / "secret"), [root])


# ── executor 项目继承白名单 ────────────────────────────────

@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")
    return reg


def _agent_with_project(tmp_path: Path, project: str = ""):
    from src.agent.models import AgentIdentity
    return AgentIdentity(id="coding_9", template_id="coding", name="代码手",
                         role="worker", manager_id="main", project=project)


class TestExecutorProjectScope:
    def test_no_project_no_restriction(self, bus, registry, tmp_path):
        ex = InteractionExecutor(bus=bus, registry=registry)
        agent = _agent_with_project(tmp_path)  # project=""
        res = ex._check_project_scope("file_read", {"path": str(tmp_path / "any")})
        assert res is None  # 框架级 agent 不启用白名单

    def test_file_read_within_roots_allowed(self, bus, registry, tmp_path, monkeypatch):
        ex = InteractionExecutor(bus=bus, registry=registry)
        agent = _agent_with_project(tmp_path, project="C")
        from src.tools import project_scope
        chain = [{"name": "C", "path": str(tmp_path / "c"), "parent": ""}]
        monkeypatch.setattr(project_scope, "_resolve_chain", lambda name: chain)
        ex._caller_agent = agent
        assert ex._check_project_scope("file_read", {"path": str(tmp_path / "c" / "f.py")}) is None

    def test_file_read_outside_rejected(self, bus, registry, tmp_path, monkeypatch):
        ex = InteractionExecutor(bus=bus, registry=registry)
        agent = _agent_with_project(tmp_path, project="C")
        from src.tools import project_scope
        chain = [{"name": "C", "path": str(tmp_path / "c"), "parent": ""}]
        monkeypatch.setattr(project_scope, "_resolve_chain", lambda name: chain)
        ex._caller_agent = agent
        err = ex._check_project_scope("file_read", {"path": str(tmp_path / "outside" / "x.py")})
        assert err is not None and "只读可访问" in err

    def test_file_write_rejects_parent(self, bus, registry, tmp_path, monkeypatch):
        ex = InteractionExecutor(bus=bus, registry=registry)
        agent = _agent_with_project(tmp_path, project="C")
        from src.tools import project_scope
        chain = [{"name": "C", "path": str(tmp_path / "c"), "parent": ""}]
        monkeypatch.setattr(project_scope, "_resolve_chain", lambda name: chain)
        ex._caller_agent = agent
        err = ex._check_project_scope("file_write", {"path": str(tmp_path / "outside" / "x.py")})
        assert err is not None and "不能写父目录" in err

    def test_file_write_own_root_allowed(self, bus, registry, tmp_path, monkeypatch):
        ex = InteractionExecutor(bus=bus, registry=registry)
        agent = _agent_with_project(tmp_path, project="C")
        from src.tools import project_scope
        chain = [{"name": "C", "path": str(tmp_path / "c"), "parent": ""}]
        monkeypatch.setattr(project_scope, "_resolve_chain", lambda name: chain)
        ex._caller_agent = agent
        assert ex._check_project_scope("file_write", {"path": str(tmp_path / "c" / "out.py")}) is None

    def test_full_execute_rejects_tool_call(self, bus, registry, tmp_path, monkeypatch):
        """execute() 全路径: file_read 越界 → ToolResult.fail (不执行工具)。"""
        from src.tools import project_scope
        chain = [{"name": "C", "path": str(tmp_path / "c"), "parent": ""}]
        monkeypatch.setattr(project_scope, "_resolve_chain", lambda name: chain)
        ex = InteractionExecutor(bus=bus, registry=registry)
        agent = _agent_with_project(tmp_path, project="C")
        res = ex.execute({"name": "file_read", "arguments": {
            "path": str(tmp_path / "outside" / "x.py")}}, agent)
        assert not res.success
        assert "只读可访问" in res.error


# ── FileTreeTool ──────────────────────────────────────────

class TestFileTreeTool:
    def test_registered(self):
        from src.tools.base import ToolRegistry
        tool = ToolRegistry.get("file_tree")
        assert tool is not None
        assert tool.name == "file_tree"
        assert "readonly" in tool.spec.permissions

    def test_lists_directory(self, tmp_path: Path):
        (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.py").write_text("x", encoding="utf-8")
        from src.tools.base import ToolRegistry
        res = ToolRegistry.execute("file_tree", path=str(tmp_path), depth=2)
        assert res.success
        assert "a.txt" in res.output
        assert "sub/" in res.output
        assert "b.py" in res.output

    def test_missing_dir(self):
        from src.tools.base import ToolRegistry
        res = ToolRegistry.execute("file_tree", path="C:/nope/nonexistent_xyz")
        assert not res.success

    def test_used_by_coding_role(self):
        pm = PermissionMatrix()
        assert pm.can_direct_use("coding", "file_tree")
        assert pm.can_direct_use("research", "file_tree")
        assert pm.can_direct_use("main", "file_tree")
