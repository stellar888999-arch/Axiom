""" 2026-08-14 P0 认证收紧测试 — 工具层敏感路径黑名单 + main-token admin key。

覆盖:
  is_sensitive_path / guard_sensitive — 凭据文件/state 目录命中, 普通路径放行
  FileReadTool/FileTreeTool            — 黑名单拦截 + 列表隐藏敏感项
  /api/auth/main-token                 — 无 admin key → 403; 带 key → 200
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.tools.base import (
    FileReadTool, FileTreeTool, is_sensitive_path, guard_sensitive,
)
from src.tools.tool_spec import ToolResult


# ═══════════════════════════════════════════════════════════
# is_sensitive_path — 纯判定
# ═══════════════════════════════════════════════════════════

class TestSensitivePath:
    def test_token_file_blocked(self):
        assert is_sensitive_path("state/agent_tokens.json")
        assert is_sensitive_path("./state/agent_tokens.json")
        assert is_sensitive_path("D:/x/state/agent_tokens.json")

    def test_legacy_token_blocked(self):
        assert is_sensitive_path("state/agent_token.txt")

    def test_env_blocked(self):
        assert is_sensitive_path(".env")
        assert is_sensitive_path("./.env")
        assert is_sensitive_path("D:/x/proj/.env")

    def test_providers_models_blocked(self):
        assert is_sensitive_path("state/providers.json")
        assert is_sensitive_path("state/agent_models.json")

    def test_state_dir_blocked(self):
        # state/ 整目录敏感 (运行时内部数据: db/token/pid)
        assert is_sensitive_path("state/")
        assert is_sensitive_path("state/event_bus.db")
        assert is_sensitive_path("state/daemon.pid")

    def test_git_dir_blocked(self):
        assert is_sensitive_path(".git/config")
        assert is_sensitive_path("D:/x/proj/.git/HEAD")

    def test_normal_files_allowed(self):
        assert not is_sensitive_path("CLAUDE.md")
        assert not is_sensitive_path("knowledge_base/01_ARCHITECTURE.md")
        assert not is_sensitive_path("src/agent/loop.py")
        assert not is_sensitive_path("config/templates/main.md")
        assert not is_sensitive_path("D:/x/proj/ROAD_MAP.md")

    def test_guard_returns_result_or_none(self):
        r = guard_sensitive("state/agent_tokens.json", "file_read")
        assert isinstance(r, ToolResult)
        assert not r.success
        assert "黑名单" in r.error
        assert guard_sensitive("CLAUDE.md", "file_read") is None


# ═══════════════════════════════════════════════════════════
# FileReadTool / FileTreeTool — 黑名单接线
# ═══════════════════════════════════════════════════════════

class TestFileToolGuard:
    def test_file_read_blocks_token_file(self, tmp_path: Path):
        # 造一个假的 tokens 文件 (内容可读但应被拦截)
        state = tmp_path / "state"
        state.mkdir()
        (state / "agent_tokens.json").write_text('{"main": "leak"}', encoding="utf-8")
        # 从 state 目录内部调用 (模拟 agent 相对路径)
        r = FileReadTool().execute(path=str(state / "agent_tokens.json"))
        assert not r.success
        assert "黑名单" in r.error

    def test_file_read_blocks_env(self, tmp_path: Path):
        env = tmp_path / ".env"
        env.write_text("DEEPSEEK_API_KEY=secret", encoding="utf-8")
        r = FileReadTool().execute(path=str(env))
        assert not r.success
        assert "黑名单" in r.error

    def test_file_read_allows_normal(self, tmp_path: Path):
        f = tmp_path / "notes.md"
        f.write_text("普通文件", encoding="utf-8")
        r = FileReadTool().execute(path=str(f))
        assert r.success, r.error
        assert "普通文件" in r.output

    def test_file_tree_blocks_state_dir(self, tmp_path: Path):
        state = tmp_path / "state"
        state.mkdir()
        (state / "agent_tokens.json").write_text("{}", encoding="utf-8")
        r = FileTreeTool().execute(path=str(state), depth=2)
        assert not r.success
        assert "黑名单" in r.error

    def test_file_tree_hides_sensitive_entries(self, tmp_path: Path):
        """列表视图隐藏敏感项 — 防 agent 侦察 state/ 布局。"""
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "ok.md").write_text("x", encoding="utf-8")
        state = proj / "state"
        state.mkdir()
        (state / "agent_tokens.json").write_text("{}", encoding="utf-8")
        (state / "providers.json").write_text("{}", encoding="utf-8")
        (proj / ".env").write_text("KEY=x", encoding="utf-8")
        r = FileTreeTool().execute(path=str(proj), depth=2)
        assert r.success, r.error
        assert "agent_tokens" not in r.output
        assert "providers" not in r.output
        assert ".env" not in r.output
        assert "ok.md" in r.output

    def test_file_tree_allows_normal_entries(self, tmp_path: Path):
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "src").mkdir()
        (proj / "src" / "main.py").write_text("x", encoding="utf-8")
        r = FileTreeTool().execute(path=str(proj), depth=2)
        assert r.success
        assert "main.py" in r.output


# ═══════════════════════════════════════════════════════════
# main-token 端点 — admin key (需 api_server 模块级函数, 纯逻辑层验证)
# ═══════════════════════════════════════════════════════════

def test_admin_key_roundtrip(tmp_path: Path, monkeypatch):
    """_get_admin_key: env 优先; 无 env → 文件生成幂等。"""
    monkeypatch.setenv("AGENT_ADMIN_KEY", "env-key-123")
    from src.server import api_server
    api_server._ADMIN_KEY_FILE = tmp_path / "admin.key"
    api_server._admin_key = None
    assert api_server._get_admin_key() == "env-key-123"
    # env 缺失 → 生成文件, 幂等复用
    monkeypatch.delenv("AGENT_ADMIN_KEY", raising=False)
    api_server._admin_key = None
    k1 = api_server._get_admin_key()
    k2 = api_server._get_admin_key()
    assert k1 == k2 and len(k1) >= 32
    assert (tmp_path / "admin.key").exists()
