"""
P2 (2026-08-15): 全局 worker 自动复活 — daemon 重建被终止的 coding:g 等。

背景: main 排查时误杀 coding:g → TERMINATED 是终态 (状态机无迁出) + main 无
spawn 工具 → 全局 worker 永不复活, 委派链死锁 (10_TODO P2 事故)。

覆盖:
  revive_global_workers — terminated 全局 worker 删除重建为规范 id + READY
  节流                  — 窗口内最多 REVIVE_MAX_PER_WINDOW 次, 防崩溃循环
  边界                  — 活跃 worker 不碰 / 项目实例不碰 / 非规范全局不碰
  ensure_core_agents    — boot 时清理 terminated 全局实例, 不生成 g2 孤儿
"""

from __future__ import annotations

import time

import pytest

from src.agent.models import AgentStatus
from src.agent.registry import AgentRegistry
from src.daemon import (GLOBAL_WORKER_SPECS, REVIVE_MAX_PER_WINDOW,
                        REVIVE_WINDOW_S, ensure_core_agents,
                        revive_global_workers)


@pytest.fixture
def registry(tmp_path) -> AgentRegistry:
    return AgentRegistry(db_path=tmp_path / "agents.db",
                         checkpoint_root=tmp_path / "ckpt")


def _spawn_ready(reg: AgentRegistry, template: str, name: str = "代码手",
                 project: str = ""):
    a = reg.spawn_worker(template, name, manager_id="main", project=project)
    reg.transition(a.id, AgentStatus.READY)
    return a


class TestReviveGlobalWorkers:
    def test_terminated_global_worker_revived_to_canonical_id(self, registry):
        coding = _spawn_ready(registry, "coding")
        assert coding.id == "coding:g"
        registry.transition(coding.id, AgentStatus.TERMINATED)

        n = revive_global_workers(registry)

        assert n == 1
        fresh = registry.get("coding:g")
        assert fresh is not None
        assert fresh.status == AgentStatus.READY
        codings = [a for a in registry.list_agents() if a.template_id == "coding"]
        assert len(codings) == 1 and codings[0].id == "coding:g"

    def test_all_three_global_workers_revived(self, registry):
        for template, _, _ in GLOBAL_WORKER_SPECS:
            a = _spawn_ready(registry, template)
            registry.transition(a.id, AgentStatus.TERMINATED)

        n = revive_global_workers(registry)

        assert n == 3
        for template, _, _ in GLOBAL_WORKER_SPECS:
            fresh = registry.get(f"{template}:g")
            assert fresh is not None and fresh.status == AgentStatus.READY

    def test_alive_worker_untouched(self, registry):
        coding = _spawn_ready(registry, "coding")
        n = revive_global_workers(registry)
        assert n == 0
        assert registry.get("coding:g").id == coding.id

    def test_throttle_blocks_repeated_revives(self, registry):
        history = {"coding": [time.monotonic() - 1] * REVIVE_MAX_PER_WINDOW}
        coding = _spawn_ready(registry, "coding")
        registry.transition(coding.id, AgentStatus.TERMINATED)

        n = revive_global_workers(registry, history=history)

        assert n == 0
        assert registry.get("coding:g").status == AgentStatus.TERMINATED

    def test_throttle_resets_after_window(self, registry):
        history = {"coding": [time.monotonic() - REVIVE_WINDOW_S - 10] * REVIVE_MAX_PER_WINDOW}
        coding = _spawn_ready(registry, "coding")
        registry.transition(coding.id, AgentStatus.TERMINATED)

        n = revive_global_workers(registry, history=history)

        assert n == 1
        assert registry.get("coding:g").status == AgentStatus.READY

    def test_throttle_records_revive_attempt(self, registry):
        history: dict[str, list[float]] = {}
        coding = _spawn_ready(registry, "coding")
        registry.transition(coding.id, AgentStatus.TERMINATED)

        revive_global_workers(registry, history=history)
        assert len(history.get("coding", [])) == 1
        # 立刻再杀再复活 → 节流只允许窗口内 REVIVE_MAX_PER_WINDOW 次
        fresh = registry.get("coding:g")
        registry.transition(fresh.id, AgentStatus.TERMINATED)
        revive_global_workers(registry, history=history)
        assert len(history["coding"]) == 2

    def test_project_instance_not_revived(self, registry):
        proj = _spawn_ready(registry, "coding", project="SomeProj")
        assert proj.id.startswith("coding@")
        registry.transition(proj.id, AgentStatus.TERMINATED)

        n = revive_global_workers(registry)

        assert n == 0
        assert registry.get("coding:g") is None  # 规范实例不存在 → 不凭空创建

    def test_non_global_template_not_revived(self, registry):
        arch = _spawn_ready(registry, "archiver")
        registry.transition(arch.id, AgentStatus.TERMINATED)

        n = revive_global_workers(registry)

        assert n == 0
        assert registry.get("archiver:g").status == AgentStatus.TERMINATED


class TestEnsureCoreAgentsPurge:
    def test_boot_purges_terminated_global_before_spawn(self, registry):
        coding = _spawn_ready(registry, "coding")
        registry.transition(coding.id, AgentStatus.TERMINATED)

        ensure_core_agents(registry)

        codings = [a for a in registry.list_agents() if a.template_id == "coding"]
        assert len(codings) == 1
        assert codings[0].id == "coding:g"  # 规范 id, 不是 coding:g2 孤儿
        assert codings[0].status == AgentStatus.READY

    def test_boot_with_alive_worker_keeps_it(self, registry):
        coding = _spawn_ready(registry, "coding")
        ensure_core_agents(registry)
        assert [a.id for a in registry.list_agents() if a.template_id == "coding"] == ["coding:g"]
        assert registry.get("coding:g").status == AgentStatus.READY

    def test_boot_registers_all_three(self, registry):
        ensure_core_agents(registry)
        for template, _, _ in GLOBAL_WORKER_SPECS:
            a = registry.get(f"{template}:g")
            assert a is not None and a.status == AgentStatus.READY
