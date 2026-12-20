"""


覆盖:
  PermissionMatrix.can_control — 控制事件发往 Worker 且 caller≠worker.manager → 拒绝
  executor delegate_task       — main 不跨 Group (收紧) / 组内 manager 可指挥自己 worker
  api_server get_event_bus     — 接 agent_resolver → HTTP 面跨 Group 兜底激活
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.agent.permissions import PermissionMatrix
from src.events.sqlite_bus import SQLiteEventBus
from src.interaction.executor import InteractionExecutor


# ── PermissionMatrix.can_control ──────────────────────────

class TestCanControl:
    def _pm(self) -> PermissionMatrix:
        return PermissionMatrix()

    def test_direct_manager_can_control_own_worker(self):
        worker = SimpleNamespace(manager_id="main", template_id="coding")
        assert self._pm().can_control("main", worker)

    def test_non_manager_rejected(self):
        worker = SimpleNamespace(manager_id="main", template_id="coding")
        assert not self._pm().can_control("research_1", worker)

    def test_sub_group_manager_can_control_own_worker(self):
        sub = SimpleNamespace(manager_id="research_1", template_id="research")
        assert self._pm().can_control("research_1", sub)

    def test_main_cannot_cross_group(self):
        """39 : 外部 (包括 main) 不能跨 Group 直接指挥内部 worker。"""
        sub = SimpleNamespace(manager_id="research_1", template_id="research")
        assert not self._pm().can_control("main", sub)

    def test_group_manager_target_allowed(self):
        """目标是 Group Manager (无 manager_id) → 跨 Group 也只准发 Manager → 放行。"""
        mgr = SimpleNamespace(manager_id=None, template_id="research")
        assert self._pm().can_control("coding_1", mgr)

    def test_none_target_allowed(self):
        """目标不存在 → 放行 (交给 System Bus 兜底 / 孤儿清理)。"""
        assert self._pm().can_control("coding_1", None)


# ── executor delegate_task 跨 Group 收紧 ───────────────────

@pytest.fixture
def bus(tmp_path: Path) -> SQLiteEventBus:
    return SQLiteEventBus(tmp_path / "evt.db")


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    reg = AgentRegistry(db_path=tmp_path / "agents.db",
                        checkpoint_root=tmp_path / "ckpt")
    reg.register_core("main", "主协调", manager_id="main")      # id="main", template=main
    coding = reg.spawn_worker("coding", "代码手", manager_id="main")
    research = reg.spawn_worker("research", "调研", manager_id="main")      # research_1
    sub = reg.spawn_worker("research", "子调研", manager_id=research.id)    # research_2, mgr=research_1
    for a in (coding, research, sub):
        try:
            reg.transition(a.id, AgentStatus.READY)
        except ValueError:
            pass
    return reg


@pytest.fixture
def executor(bus: SQLiteEventBus, registry: AgentRegistry) -> InteractionExecutor:
    return InteractionExecutor(bus=bus, registry=registry,
                               permissions=PermissionMatrix())


class TestExecutorCrossGroup:
    def _by_template(self, registry, template, manager_id=None):
        for a in registry.list_agents():
            if a.template_id == template and (manager_id is None or a.manager_id == manager_id):
                return a
        raise AssertionError(f"{template} mgr={manager_id} not found")

    def test_main_delegates_to_own_worker_ok(self, executor, registry):
        main = registry.get("main")
        coding = self._by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "改代码"}},
            main)
        assert r.success, r.error

    def test_sub_group_manager_delegates_own_worker_ok(self, executor, registry):
        research = self._by_template(registry, "research", manager_id="main")   # research_1
        sub = self._by_template(registry, "research", manager_id=research.id)   # research_2
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": sub.id, "requirement": "调研"}},
            research)
        assert r.success, r.error

    def test_main_cross_group_rejected(self, executor, registry):
        """main 不跨 Group: 直指 research_2 (manager research_1) → 拒绝 (39 )。"""
        main = registry.get("main")
        research = self._by_template(registry, "research", manager_id="main")
        sub = self._by_template(registry, "research", manager_id=research.id)
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": sub.id, "requirement": "调研"}},
            main)
        assert not r.success
        assert "跨 Group" in r.error

    def test_cross_group_rejected(self, executor, registry):
        """research_1 直指 coding_1 (manager main) → 拒绝 (外部不跨 Group)。"""
        research = self._by_template(registry, "research", manager_id="main")
        coding = self._by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "改代码"}},
            research)
        assert not r.success
        assert "跨 Group" in r.error

    def test_worker_cannot_forge_manager_id(self, executor, registry):
        """R8: manager_id 参数不可信 — research 传 manager_id="main" 冒充 main
        跨 Group 派发 → 拒绝 (权限提升修复)。曾 delegator_ctrl="main" → can_control 放行。"""
        research = self._by_template(registry, "research", manager_id="main")  # research_1
        coding = self._by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "改代码",
                           "manager_id": "main"}},
            research)
        assert not r.success
        assert "manager_id" in r.error
        # 冒充别的 manager id (research_1 自己组的 worker) 也不行
        r2 = executor.execute(
            {"id": "c2", "name": "delegate_task",
             "arguments": {"agent_id": coding.id, "requirement": "改代码",
                           "manager_id": "someone_else"}},
            research)
        assert not r2.success
        assert "manager_id" in r2.error
        # 用自己的身份派发自己组的 worker → 仍成功 (不误伤)
        sub = self._by_template(registry, "research", manager_id=research.id)
        r3 = executor.execute(
            {"id": "c3", "name": "delegate_task",
             "arguments": {"agent_id": sub.id, "requirement": "调研"}},
            research)
        assert r3.success, r3.error


class TestKillAgent:
    """C14 (2026-08-12): kill_agent 协作工具 — K-1 层级终止权限 (39 b)。

    main 可终止任意 / 管理层只能终止自己 spawn 的 worker / worker 角色无权用。
    """

    def _by_template(self, registry, template, manager_id=None):
        for a in registry.list_agents():
            if a.template_id == template and (manager_id is None or a.manager_id == manager_id):
                return a
        raise AssertionError(f"{template} mgr={manager_id} not found")

    def test_main_kills_own_worker(self, executor, registry):
        main = registry.get("main")
        coding = self._by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "kill_agent",
             "arguments": {"agent_id": coding.id}},
            main)
        assert r.success, r.error
        assert registry.get(coding.id).status == AgentStatus.TERMINATED

    def test_manager_kills_own_subworker(self, executor, registry):
        research = self._by_template(registry, "research", manager_id="main")   # research_1
        sub = self._by_template(registry, "research", manager_id=research.id)   # research_2
        r = executor.execute(
            {"id": "c", "name": "kill_agent",
             "arguments": {"agent_id": sub.id}},
            research)
        assert r.success, r.error
        assert registry.get(sub.id).status == AgentStatus.TERMINATED

    def test_main_kills_any(self, executor, registry):
        main = registry.get("main")
        research = self._by_template(registry, "research", manager_id="main")
        sub = self._by_template(registry, "research", manager_id=research.id)
        r = executor.execute(
            {"id": "c", "name": "kill_agent",
             "arguments": {"agent_id": sub.id}},
            main)
        assert r.success, r.error

    def test_worker_role_rejected(self, executor, registry):
        """worker 角色不在 kill_agent 角色矩阵 → 角色层拒绝 (41 )。"""
        coding = self._by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "kill_agent",
             "arguments": {"agent_id": "main"}},
            coding)
        assert not r.success
        assert "无权使用协作工具" in (r.error or "")

    def test_manager_cannot_kill_others_worker(self, executor, registry):
        research = self._by_template(registry, "research", manager_id="main")
        coding = self._by_template(registry, "coding")
        r = executor.execute(
            {"id": "c", "name": "kill_agent",
             "arguments": {"agent_id": coding.id}},
            research)
        assert not r.success
        assert "只能终止自己 spawn" in (r.error or "")

    def test_kill_missing_agent(self, executor, registry):
        main = registry.get("main")
        r = executor.execute(
            {"id": "c", "name": "kill_agent",
             "arguments": {"agent_id": "nobody"}},
            main)
        assert not r.success
        assert "不存在" in (r.error or "")


# ── api_server get_event_bus 接 resolver ──────────────────

def test_api_get_event_bus_wires_resolver(monkeypatch):
    """N10: api_server 的 bus 构造时接 agent_resolver → HTTP 面跨 Group 兜底激活。"""
    import src.server.api_server as api_server

    captured: dict = {}

    class Recorder:
        def __init__(self, db_path, agent_resolver=None):
            captured["resolver"] = agent_resolver
            captured["path"] = db_path

    monkeypatch.setattr("src.events.sqlite_bus.SQLiteEventBus", Recorder)
    monkeypatch.setattr(api_server, "_event_bus", None)  # 重置模块级单例
    api_server.get_event_bus()
    assert captured["resolver"] is not None, "get_event_bus 未接 agent_resolver"

    # resolver 接 fake registry: 目标是 main 的 worker → 查回 manager_id
    class _Ag:
        def __init__(self, mgr):
            self.manager_id = mgr

    class _Reg:
        def get(self, aid):
            return {"coding_1": _Ag("main"), "research_2": _Ag("research_1")}.get(aid)

    api_server.get_agent_registry = lambda: _Reg()
    resolve = captured["resolver"]
    assert resolve("coding_1").manager_id == "main"
    assert resolve("research_2").manager_id == "research_1"
    assert resolve("ghost") is None

    # 兜底语义: 该 resolver 配到 bus → 越级控制事件被拒 (N2 已测, 此处只证 resolver 形状)
    assert not PermissionMatrix().can_control("main", resolve("research_2"))
