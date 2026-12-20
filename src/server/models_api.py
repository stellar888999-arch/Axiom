"""
自研模型列表 API (2026-08-10, 用户拍板"provider 重做 = 抛弃 opencode 全自研化")

替代前端 models context 依赖的 opencode `useProviders` —
后端暴露 /api/models 返回**我们自己的**模型体系 (providers.yaml + 26 路由 + model_capabilities)，
前端模型选择器从后端拉, 不再连 opencode server 拿模型目录。

返回结构:
  models:  [{id, provider, name, hint, thinking, vision, roles, available}]
  defaults: {role: model_id}   # 26 路由角色默认
  active:  [可用模型 id]
"""

from __future__ import annotations

from typing import Any

from src.model_adapter.responses import PRO_MODEL, PRO_PROVIDER, pro_available


def _model_catalog() -> list[dict]:
    """核心模型目录 (hint 档位 + 视觉模型)。能力从 model_capabilities 判。"""
    try:
        from src.deepseek.model_capabilities import get_model_capabilities
    except Exception:
        get_model_capabilities = None

    def _caps(model_id: str) -> dict:
        if get_model_capabilities is None:
            return {"thinking": False, "vision": False}
        try:
            c = get_model_capabilities(model_id)

            return {"thinking": bool(getattr(c, "thinking_supported", False)),
                    "vision": bool(getattr(c, "supports_vision", False))}
        except Exception:
            return {"thinking": False, "vision": False}

    base = [
        {"id": PRO_MODEL, "provider": PRO_PROVIDER, "hint": "pro",
         "name": "GPT-6.1 Sol (MuzeAI)", "roles": ["main", "planner"],
         "cost_tier": "high", "vision": False, "thinking": True,
         "available": pro_available()},
        {"id": "deepseek-flash", "provider": "deepseek_flash", "hint": "flash",
         "name": "DeepSeek V4.1 Flash", "roles": ["coding", "research", "experiment",
                                                "memory_manager", "sub_chat", "archiver"],
         "cost_tier": "free", "vision": False},
        {"id": "deepseek-reasoner", "provider": "deepseek", "hint": "reasoner",
         "name": "DeepSeek Reasoner", "roles": [], "cost_tier": "high", "vision": False},
        {"id": "MiMo-V2.5", "provider": "vision", "hint": "vision",
         "name": "MiMo V2.5 (视觉)", "roles": [], "cost_tier": "free", "vision": True},
    ]
    for m in base:
        m.setdefault("thinking", _caps(m["id"]).get("thinking", False))
    return base


def _provider_keys() -> dict[str, str]:
    """providers.yaml: provider → api_key_env (判断可用性)。"""
    try:
        import yaml
        from src.paths import PROJECT_ROOT
        data = yaml.safe_load((PROJECT_ROOT / "config" / "providers.yaml").read_text(encoding="utf-8"))
        return {name: str(cfg.get("api_key_env") or "") for name, cfg in data.items()
                if isinstance(cfg, dict)}
    except Exception:
        return {}


def _available(model_id: str, provider: str) -> bool:
    """模型可用性 = 对应 provider 的 api_key_env 环境变量存在 (或无 key 需求)。"""
    import os
    keys = _provider_keys()
    env = keys.get(provider, "")
    if not env:
        return True  # 免费源 (arxiv 等) 或未配置 → 视为可用
    return bool(os.environ.get(env))


def get_models() -> dict:
    """GET /api/models — 自研模型列表。


    + 获取的模型 — 曾只返回硬编码核心目录 (deepseek/mimo), 用户添加的 OpenCode
    Zen/Go 等不出现在 /api/models → useModels (普通对话/agent) 看不到 → 不同步。
    """
    catalog = _model_catalog()
    # 合并 ProviderStore: 用户添加的 provider + 获取的模型 (去重)
    try:
        from src.server.provider_store import ProviderStore
        seen = {(m["id"], m["provider"]) for m in catalog}
        for p in ProviderStore().list():
            mids = list(p.get("models") or [])
            if p.get("default_model"):
                mids = [p["default_model"]] + [m for m in mids if m != p["default_model"]]
            for mid in mids:
                if (mid, p["id"]) in seen:
                    continue
                seen.add((mid, p["id"]))
                catalog.append({
                    "id": mid, "provider": p["id"], "name": mid,
                    "hint": "", "roles": [], "cost_tier": "custom",
                    "thinking": False, "vision": False,
                    "available": bool(p.get("api_key")),
                })
    except Exception:
        pass
    except Exception:
        pass
    # 核心目录用 env 判断可用; 合并条目 (用户 provider) 已在上面按 api_key 设 available
    for m in catalog:
        if m.get("available") is None:
            m["available"] = _available(m["id"], m["provider"])
    # 26 路由默认 (roles 聚合)
    defaults: dict[str, str] = {}
    for m in catalog:
        for role in m.get("roles", []):
            defaults[role] = m["id"]
    active = [m["id"] for m in catalog if m["available"]]
    return {
        "ok": True,
        "models": catalog,
        "defaults": defaults,
        "active": active,
        "time": __import__("datetime").datetime.now().isoformat(),
    }
