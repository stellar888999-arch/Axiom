"""
T7 动态权限测试 (2026-08-06) — test_permissions_dynamic。
验证临时授权: grant → can_direct_use → 过期回收 → revoke。
"""
from __future__ import annotations

import time
import pytest


# ── Fixtures ─────────────────────────────────────────────

@pytest.fixture
def pm():
    """PermissionMatrix — 使用临时目录避免碰真实 config。"""
    from src.agent.permissions import PermissionMatrix, _shared_temporary
    # 清理模块级共享表
    _shared_temporary.clear()
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        # 空配置文件 = 只有内置默认
        cfg = os.path.join(td, "permissions.yaml")
        yield PermissionMatrix(path=cfg)
    _shared_temporary.clear()


@pytest.fixture
def registry_stub(monkeypatch):
    """Stub get_agent_registry → 返回 mock registry (research_1 → template_id=research)。"""
    class MockAgent:
        def __init__(self, agent_id, template_id):
            self.id = agent_id
            self.template_id = template_id

    class MockRegistry:
        def get(self, agent_id):
            if agent_id == "research_1":
                return MockAgent("research_1", "research")
            return None

    monkeypatch.setattr(
        "src.server.api_server.get_agent_registry",
        lambda: MockRegistry()
    )


# ── 测试 ─────────────────────────────────────────────────

class TestGrantTemporary:
    """grant_temporary 基础行为。"""

    def test_grant_success(self, pm, registry_stub):
        """正常授权 → granted=True。"""
        result = pm.grant_temporary("research_1", ["file_read", "shell"], ttl_s=300)
        assert result["granted"] is True
        assert result["agent_id"] == "research_1"
        assert "tools" in result
        assert "expires_at" in result

    def test_grant_empty_tools(self, pm):
        """空 tools → 拒绝。"""
        result = pm.grant_temporary("research_1", [], ttl_s=300)
        assert result["granted"] is False

    def test_grant_invalid_ttl(self, pm):
        """ttl_s 超出 1-3600 → 拒绝。"""
        result = pm.grant_temporary("research_1", ["file_read"], ttl_s=0)
        assert result["granted"] is False
        result2 = pm.grant_temporary("research_1", ["file_read"], ttl_s=9999)
        assert result2["granted"] is False

    def test_grant_empty_agent_id(self, pm):
        """空 agent_id → 拒绝。"""
        result = pm.grant_temporary("", ["file_read"], ttl_s=300)
        assert result["granted"] is False


class TestCanDirectUse:
    """can_direct_use 动态授权优先于静态白名单。"""

    def test_temporary_grant_allows(self, pm, registry_stub):
        """grant 后在 ttl 内 → can_direct_use=True。"""
        pm.grant_temporary("research_1", ["shell"], ttl_s=300)
        assert pm.can_direct_use("research_1", "shell") is True

    def test_temporary_grant_by_role(self, pm, registry_stub):
        """grant 同时按 agent_id + template_id 双键存储 → role 查也能命中。"""
        pm.grant_temporary("research_1", ["shell"], ttl_s=300)
        # T7-2: 也按 template_id (role="research") 查 → 应命中
        assert pm.can_direct_use("research", "shell") is True

    def test_expired_grant_denied(self, pm, registry_stub):
        """过期授权 → 拒绝 (惰性清理)。"""
        # 直接操作 _shared_temporary 模拟过期
        from src.agent.permissions import _shared_temporary
        _shared_temporary["test_agent"] = (time.time() - 10, {"shell"})
        assert pm.can_direct_use("test_agent", "shell") is False

    def test_no_grant_falls_back_to_static(self, pm):
        """无临时授权 → 查静态白名单（main 默认有 file_read 等）。"""
        # main 默认白名单含常用读工具
        assert pm.can_direct_use("main", "file_read") is True

    def test_no_grant_no_static_denied(self, pm):
        """既无临时授权也不在静态白名单 → 拒绝。"""
        # "nonexistent" 不在任何白名单
        assert pm.can_direct_use("nonexistent", "dangerous_tool") is False


class TestRevokeTemporary:
    """revoke_temporary 撤销授权。"""

    def test_revoke_success(self, pm, registry_stub):
        """grant 后 revoke → can_direct_use=False。"""
        pm.grant_temporary("research_1", ["shell"], ttl_s=300)
        assert pm.can_direct_use("research_1", "shell") is True

        result = pm.revoke_temporary("research_1")
        assert result["revoked"] is True
        assert pm.can_direct_use("research_1", "shell") is False

    def test_revoke_nonexistent(self, pm):
        """revoke 不存在的 agent → revoked=False。"""
        result = pm.revoke_temporary("nonexistent")
        assert result["revoked"] is False

    def test_revoke_also_clears_role_key(self, pm, registry_stub):
        """revoke 同时清 agent_id 和 role 双键。"""
        pm.grant_temporary("research_1", ["shell"], ttl_s=300)
        pm.revoke_temporary("research_1")
        # role 键也应清
        assert pm.can_direct_use("research", "shell") is False


class TestListTemporary:
    """list_temporary 列出活跃授权。"""

    def test_list_active_grants(self, pm, registry_stub):
        """grant 后在列表可见。"""
        pm.grant_temporary("research_1", ["shell", "file_read"], ttl_s=300)
        active = pm.list_temporary()
        assert len(active) >= 1
        grants_by_id = {g["agent_id"]: g for g in active}
        assert "research_1" in grants_by_id or "research" in grants_by_id

    def test_list_filters_expired(self, pm, registry_stub):
        """过期的授权不在列表中。"""
        from src.agent.permissions import _shared_temporary
        _shared_temporary["expired_agent"] = (time.time() - 10, {"shell"})
        active = pm.list_temporary()
        assert not any(g["agent_id"] == "expired_agent" for g in active)

    def test_list_empty_initially(self, pm):
        """初始无临时授权 → 空列表。"""
        assert pm.list_temporary() == []
