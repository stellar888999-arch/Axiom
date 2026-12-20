"""


覆盖:
  ToolRegistry    — codex_exec 注册 + schema 确定性排序
  CodexExecTool   — mock CodexWorker: 成功/失败/缺 task
  PermissionMatrix— coding 可直接用, research 不行 (白名单强制)
  AgentLoop._build_tools — coding agent 的工具集含 codex_exec
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.base import ToolRegistry
from src.tools.codex_exec import CodexExecTool
from src.tools.tool_spec import ToolResult


class TestRegistration:
    def test_codex_exec_registered(self):
        assert "codex_exec" in ToolRegistry.list_tools()
        tool = ToolRegistry.get("codex_exec")
        assert isinstance(tool, CodexExecTool)
        assert tool.spec.provider == "codex"
        assert tool.spec.timeout_s == 600
        assert tool.spec.cost_tier == "api_costly"

    def test_schema_deterministic_sorted(self):
        """schema 确定性排序 — codex_exec 位置稳定 (Prefix Cache 友好, C2)。"""
        schemas = ToolRegistry.get_schemas_sorted()
        names = [s["name"] for s in schemas]
        assert names == sorted(names)
        assert "codex_exec" in names
        entry = next(s for s in schemas if s["name"] == "codex_exec")
        assert "task" in entry["parameters"].get("properties", {})
        assert entry["parameters"].get("required") == ["task"]


class TestCodexExecTool:
    def test_missing_task_fails(self):
        r = CodexExecTool().execute()
        assert not r.success
        assert "validation" in (r.error or "")   # 参数校验拦截 (缺 task)

    def test_success_wraps_worker(self, monkeypatch):
        """mock CodexWorker → CodexResult(success) → ToolResult.ok 结构化。"""
        import src.worker.codex_worker as cw_mod

        class FakeResult:
            success = True
            output = "已重构 controller.py"
            files_changed = ["controller.py"]
            worktree_path = ".worktrees/abc"
            duration_s = 12.3
            usage = {"prompt_tokens": 100}
            model = "deepseek-v4-flash"
            error = ""

        captured: dict = {}

        class FakeWorker:
            def __init__(self, *a, **kw):
                pass

            def run(self, **kw):
                captured["task"] = kw.get("task")
                captured["worktree"] = kw.get("worktree")
                return FakeResult()

        monkeypatch.setattr(cw_mod, "CodexWorker", FakeWorker)
        r = CodexExecTool().execute(task="重构 controller", worktree=True)
        assert r.success, r.error
        assert captured["task"] == "重构 controller"
        assert captured["worktree"] is True
        assert r.output["output"] == "已重构 controller.py"
        assert r.output["files_changed"] == ["controller.py"]

    def test_failure_wraps_worker_error(self, monkeypatch):
        import src.worker.codex_worker as cw_mod

        class FakeResult:
            success = False
            output = ""
            error = "codex CLI 超时"
            files_changed = []
            worktree_path = None
            duration_s = 600.0
            usage = {}
            model = ""

        class FakeWorker:
            def __init__(self, *a, **kw):
                pass

            def run(self, **kw):
                return FakeResult()

        monkeypatch.setattr(cw_mod, "CodexWorker", FakeWorker)
        r = CodexExecTool().execute(task="fix bug")
        assert not r.success
        assert "codex CLI 超时" in (r.error or "")

    def test_worktree_default_true(self):
        """默认 worktree=True — 并发安全隔离。"""
        assert CodexExecTool.spec.input_schema["properties"]["worktree"]["default"] is True


class TestPermissions:
    def test_coding_can_direct_use(self):
        from src.agent.permissions import PermissionMatrix
        assert PermissionMatrix().can_direct_use("coding", "codex_exec")

    def test_other_roles_cannot(self):
        from src.agent.permissions import PermissionMatrix
        pm = PermissionMatrix()
        assert not pm.can_direct_use("research", "codex_exec")
        assert not pm.can_direct_use("main", "codex_exec")   # main 硬约束: 只读+git+协调


class TestAgentLoopTools:
    def test_coding_build_tools_includes_codex(self, tmp_path):
        """coding agent 的 _build_tools → direct_use 白名单 → codex_exec 在列。"""
        from src.events.sqlite_bus import SQLiteEventBus
        from src.agent.models import AgentStatus
        from src.agent.registry import AgentRegistry
        from src.agent.loop import AgentLoop
        from src.events.group_bus import GroupBus
        from src.interaction.executor import InteractionExecutor
        from src.interaction.loop import InteractionLoop
        from src.agent.permissions import PermissionMatrix

        # P2 (2026-08-06): tmp_path 隔离 — 曾写生产 state/
        state_dir = tmp_path / "state"
        state_dir.mkdir(exist_ok=True)
        bus = SQLiteEventBus(state_dir / "test_evt.db")
        reg = AgentRegistry(db_path=state_dir / "test_reg.db",
                            checkpoint_root=state_dir / "ckpt")
        reg.register_core("main", "主协调", manager_id="main")
        coding = reg.spawn_worker("coding", "代码手", manager_id="main")
        reg.transition(coding.id, AgentStatus.READY)
        gb = GroupBus(bus, coding.id, "main")
        ex = InteractionExecutor(bus=bus, registry=reg,
                                 permissions=PermissionMatrix())
        loop = AgentLoop(agent=coding, group_bus=gb,
                         interaction_loop=InteractionLoop(executor=ex,
                                                          api_engine=None),
                         registry=reg, system_bus=bus, frontend=None)
        tools = loop._build_tools()
        names = {t["name"] for t in tools}
        assert "codex_exec" in names
        assert "shell" in names and "git" in names  # 平级
