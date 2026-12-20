"""per-agent token (S8, 2026-08-05) — 会话身份替代单系统 token。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


@pytest.fixture
def tokens(monkeypatch, tmp_path):
    from src.agent import tokens as t
    # 指向临时文件, 隔离真实 state/agent_tokens.json
    monkeypatch.setattr(t, "AGENT_TOKENS_FILE", tmp_path / "agent_tokens.json")
    monkeypatch.setattr(t, "LEGACY_SYSTEM_TOKEN_FILE", tmp_path / "agent_token.txt")
    t._cache = None
    yield t
    t._cache = None


def test_issue_token_idempotent(tokens):
    tok1 = tokens.issue_token("main_1")
    tok2 = tokens.issue_token("main_1")
    assert tok1 == tok2  # 幂等
    assert len(tok1) >= 32


def test_resolve_identity_per_agent(tokens):
    main_tok = tokens.issue_token("main_1")
    coding_tok = tokens.issue_token("coding_1")
    assert tokens.resolve_identity(main_tok) == "main_1"
    assert tokens.resolve_identity(coding_tok) == "coding_1"
    # 各自 token 不能互认
    assert tokens.resolve_identity(coding_tok) != "main_1"


def test_resolve_identity_unknown_none(tokens):
    tokens.issue_token("main_1")
    assert tokens.resolve_identity("wrong-token") is None
    assert tokens.resolve_identity(None) is None


def test_legacy_system_token_maps_to_main(tokens):
    # 旧单系统 token (agent_token.txt) → 视为 main (迁移期 bootstrap)
    tokens.LEGACY_SYSTEM_TOKEN_FILE.write_text("legacy-sys-token", encoding="utf-8")
    assert tokens.resolve_identity("legacy-sys-token") == "main"
    assert tokens.issue_token("main_1") != "legacy-sys-token"
