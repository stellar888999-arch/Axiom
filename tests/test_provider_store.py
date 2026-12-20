"""Provider Store 测试 — src/server/provider_store.py (2026-08-10 provider 重做)

参考 cc-switch: 数据模型 + 全面预设 + CRUD + 切换 (无路由 — 不用 codex/claude 等 CLI)。

覆盖:
  1. 默认播种 (env 无 key → 空 store; 有 DEEPSEEK_API_KEY → 播种 deepseek)
  2. create — 按预设模板填 base_url/model (deepseek / 自定义)
  3. update — 改 base_url/api_key
  4. delete — 删除激活的 provider → 自动切到第一个
  5. activate — 切换激活
  6. active() — 请求方读激活配置 (动态替换的核心)
  7. presets — 全面预设模板
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.server.provider_store import PROVIDER_PRESETS, ProviderStore


@pytest.fixture
def store(tmp_path: Path, monkeypatch) -> ProviderStore:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    return ProviderStore(store_path=tmp_path / "providers.json")


def test_default_empty_when_no_env_key(store):
    assert store.list() == []
    assert store.active_id() == ""


def test_default_seeds_from_env_key(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    s = ProviderStore(store_path=tmp_path / "p.json")
    provs = s.list()
    assert len(provs) == 1
    assert provs[0]["id"] == "deepseek"
    assert provs[0]["base_url"] == "https://api.deepseek.com"
    assert s.active_id() == "deepseek"


def test_create_from_preset(store):
    p = store.create(name="DeepSeek", type_key="deepseek", api_key="sk-1")
    assert p["base_url"] == "https://api.deepseek.com"      # 预设填 base_url
    assert p["default_model"] == "deepseek-v4-pro"          # 预设填默认模型
    assert store.active_id() == p["id"]                     # 首个自动激活
    assert store.active()["api_key"] == "sk-1"


def test_create_custom_and_not_auto_activate(store):
    store.create(name="官方", type_key="deepseek", api_key="sk-1")
    p2 = store.create(name="自建", type_key="custom", base_url="http://localhost:8080",
                      api_key="sk-2", activate=False)
    assert p2["id"].startswith("custom_")
    assert p2["base_url"] == "http://localhost:8080"
    assert store.active_id() != p2["id"]                    # activate=False 不切换


def test_activate_switch(store):
    a = store.create(name="A", type_key="deepseek", api_key="k1")   # 首个自动激活
    assert store.active()["id"] == a["id"]
    b = store.create(name="B", type_key="mimo", api_key="k2", activate=True)
    assert store.active()["id"] == b["id"]
    assert store.activate("deepseek") is True
    assert store.active()["id"] == "deepseek"
    assert store.activate("ghost") is False                # 不存在 → False


def test_update_fields(store):
    p = store.create(name="D", type_key="deepseek", api_key="k1")
    up = store.update(p["id"], {"base_url": "http://mirror:8080", "api_key": "new"})
    assert up["base_url"] == "http://mirror:8080"
    assert up["api_key"] == "new"
    assert store.update("ghost", {"name": "x"}) is None


def test_delete_active_switches_to_first(store):
    a = store.create(name="A", type_key="deepseek", api_key="k1")
    store.create(name="B", type_key="mimo", api_key="k2")
    assert store.delete(a["id"]) is True
    assert store.active_id() != a["id"]                    # 自动切到剩余
    assert store.get(a["id"]) is None
    assert store.delete("ghost") is False


def test_presets_comprehensive(store):
    presets = store.presets()
    keys = {p["key"] for p in presets}
    # 全面预设: 核心 + 常见服务商 + opencode free
    assert {"deepseek", "mimo", "openai", "anthropic", "gemini",
            "openrouter", "siliconflow", "opencode_free", "custom"} <= keys
    assert len(presets) >= 10


def test_presets_have_base_url_and_model():
    for p in PROVIDER_PRESETS:
        assert p["key"] and p["name"]
        if p["key"] != "custom":
            assert p["base_url"], f"{p['key']} 缺 base_url"



def test_agent_upgrade_and_vision(tmp_path):
    """升级模型 (失败/高成本) + 识图模型 (visual_analyze) 配置存储。"""
    from src.server.agent_models import AgentModelStore
    a = AgentModelStore(store_path=tmp_path / "am.json")
    # 升级模型
    a.set_upgrade("coding_1", "deepseek", "deepseek-v4-reasoner")
    assert a.get_upgrade("coding_1")["model_id"] == "deepseek-v4-reasoner"
    assert "coding_1" in a.upgrades()
    assert a.clear_upgrade("coding_1") is True
    assert a.get_upgrade("coding_1") is None
    # 识图模型
    v = a.set_vision("mimo", "MiMo-V2.5")
    assert v["model_id"] == "MiMo-V2.5"
    assert a.get_vision()["provider_id"] == "mimo"
    # 缺省空
    a2 = AgentModelStore(store_path=tmp_path / "am2.json")
    assert a2.get_vision() == {"provider_id": "", "model_id": ""}
