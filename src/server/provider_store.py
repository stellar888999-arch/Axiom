"""
Provider Store — 自研 provider 配置管理 (2026-08-10, 用户拍板参考 cc-switch 设计)

cc-switch 式 provider 管理 (但无路由 — 我们不用 codex/claude code 等 CLI):
  - provider 存 state/providers.json (原子写), 每 provider = {id, name, type, base_url, api_key, models}
  - PRESETS: 全面预设模板 (DeepSeek/MiMo/OpenAI/Anthropic/Gemini/OpenRouter/硅基流动/opencode free 等)
  - 动态切换: active_id 决定后端请求用哪个 provider (create_deepseek_adapter 读激活配置)
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT


# ═══════════════════════════════════════════════════════════
# 预设模板 — 参考 cc-switch 全面支持, 用户可自定义任意 base_url
# ═══════════════════════════════════════════════════════════

PROVIDER_PRESETS: list[dict] = [
    {"key": "deepseek", "name": "DeepSeek", "base_url": "https://api.deepseek.com",
     "default_model": "deepseek-v4-pro", "protocol": "openai_compatible",
     "desc": "深度求索官方 (主模型)"},
    {"key": "deepseek_flash", "name": "DeepSeek Flash", "base_url": "https://api.deepseek.com",
     "default_model": "deepseek-flash", "protocol": "openai_compatible",
     "desc": "深度求索 Flash 档"},
    {"key": "mimo", "name": "MiMo (视觉)", "base_url": "https://api.xiaomimimo.com/v1",
     "default_model": "MiMo-V2.5", "protocol": "openai_compatible",
     "desc": "小米 MiMo 视觉模型"},
    {"key": "openai", "name": "OpenAI", "base_url": "https://api.openai.com/v1",
     "default_model": "gpt-4o", "protocol": "openai_compatible", "desc": "OpenAI 官方"},
    {"key": "anthropic", "name": "Anthropic", "base_url": "https://api.anthropic.com",
     "default_model": "claude-opus-4-8", "protocol": "anthropic", "desc": "Anthropic Claude"},
    {"key": "gemini", "name": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta",
     "default_model": "gemini-2.5-pro", "protocol": "google", "desc": "Google Gemini"},
    {"key": "openrouter", "name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
     "default_model": "deepseek/deepseek-chat", "protocol": "openai_compatible",
     "desc": "OpenRouter 聚合 (一个 key 多模型)"},
    {"key": "siliconflow", "name": "硅基流动 SiliconFlow", "base_url": "https://api.siliconflow.cn/v1",
     "default_model": "deepseek-ai/DeepSeek-V3", "protocol": "openai_compatible",
     "desc": "硅基流动 (国内聚合)"},
    {"key": "moonshot", "name": "Kimi Moonshot", "base_url": "https://api.moonshot.cn/v1",
     "default_model": "kimi-k2.5", "protocol": "openai_compatible", "desc": "月之暗面 Kimi"},
    {"key": "zhipu", "name": "智谱 Zhipu", "base_url": "https://open.bigmodel.cn/api/paas/v4",
     "default_model": "glm-4-plus", "protocol": "openai_compatible", "desc": "智谱 GLM"},
    {"key": "volcengine", "name": "火山方舟 Volcengine", "base_url": "https://ark.cn-beijing.volces.com/api/v3",
     "default_model": "doubao-pro-32k", "protocol": "openai_compatible", "desc": "火山引擎豆包"},

    {"key": "opencode_zen", "name": "OpenCode Zen (免费)", "base_url": "https://opencode.ai/zen/v1",
     "default_model": "", "protocol": "openai_compatible",
     "desc": "OpenCode Zen 免费模型 (模型点'获取模型'拉取, key 自己填)"},
    {"key": "opencode_go", "name": "OpenCode Go (订阅)", "base_url": "https://opencode.ai/zen/go/v1",
     "default_model": "", "protocol": "openai_compatible",
     "desc": "OpenCode Go 订阅模型 (模型点'获取模型'拉取, key 自己填)"},
    {"key": "custom", "name": "自定义 (任意 OpenAI 兼容)", "base_url": "",
     "default_model": "", "protocol": "openai_compatible",
     "desc": "任意 base_url + key 的自建/中转服务"},
]

# 特殊 provider: opencode free (普通对话网关, 非 openai_compatible)
OPCODE_FREE_PRESET = {
    "key": "opencode_free", "name": "OpenCode Free (对话网关)", "base_url": "",
    "default_model": "", "protocol": "opencode", "desc": "OpenCode 免费网关 (普通对话用)"}


# ═══════════════════════════════════════════════════════════
# ProviderStore
# ═══════════════════════════════════════════════════════════

class ProviderStore:
    """provider 配置存储 — state/providers.json (原子写) + 切换。

    provider 字段: {id, name, type(预设 key), base_url, api_key, api_key_env?,
                    default_model, protocol, desc, created_at}
    active_id: 当前激活 provider (后端请求用它)。
    """

    def __init__(self, store_path: str | Path | None = None):
        self.path = Path(store_path) if store_path \
            else PROJECT_ROOT / "state" / "providers.json"
        self._lock = threading.Lock()
        self._ensure_default()

    def _ensure_default(self) -> None:
        """首次运行: 从 env 现有的 key 播种默认 provider (DeepSeek/MiMo 若有)。"""
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        providers = []
        active_id = ""
        # DeepSeek 主模型
        dsk = os.environ.get("DEEPSEEK_API_KEY", "")
        if dsk:
            providers.append({
                "id": "deepseek", "name": "DeepSeek", "type": "deepseek",
                "base_url": "https://api.deepseek.com", "api_key": dsk,
                "default_model": "deepseek-v4-pro", "protocol": "openai_compatible",
                "desc": "深度求索官方", "created_at": datetime.now().isoformat(),
            })
            active_id = "deepseek"
        # MiMo 视觉
        mimo = os.environ.get("MIMO_API_KEY", "")
        if mimo:
            providers.append({
                "id": "mimo", "name": "MiMo (视觉)", "type": "mimo",
                "base_url": "https://api.xiaomimimo.com/v1", "api_key": mimo,
                "default_model": "MiMo-V2.5", "protocol": "openai_compatible",
                "desc": "小米 MiMo 视觉", "created_at": datetime.now().isoformat(),
            })
        self._write({"providers": providers, "active_id": active_id})

    def _read(self) -> dict:
        if not self.path.exists():
            return {"providers": [], "active_id": ""}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"providers": [], "active_id": ""}

    def _write(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ── 查询 ──

    def list(self) -> list[dict]:
        with self._lock:
            return self._read()["providers"]

    def get(self, provider_id: str) -> dict | None:
        with self._lock:
            return next((p for p in self._read()["providers"] if p["id"] == provider_id), None)

    def active(self) -> dict | None:
        """当前激活 provider 配置 (供请求方读取)。"""
        with self._lock:
            data = self._read()
            return next((p for p in data["providers"]
                         if p["id"] == data.get("active_id", "")), None)

    def active_id(self) -> str:
        with self._lock:
            return self._read().get("active_id", "")

    # ── 增删改切 ──

    def create(self, name: str, type_key: str, base_url: str = "",
               api_key: str = "", default_model: str = "", protocol: str | None = None,
               activate: bool = False) -> dict:
        """添加 provider。type_key 用预设 key (找不到 → 自定义)。"""
        preset = next((p for p in PROVIDER_PRESETS if p["key"] == type_key), None)
        if preset is None and type_key != "custom":
            preset = {"key": type_key, "name": name or type_key, "base_url": base_url,
                      "default_model": default_model, "protocol": "openai_compatible",
                      "desc": ""}
        pid = type_key if type_key != "custom" else f"custom_{datetime.now().strftime('%H%M%S')}"
        # 防重名: 已存在同 id → 追加后缀
        if self.get(pid):
            pid = f"{pid}_{datetime.now().strftime('%H%M%S')}"
        provider = {
            "id": pid, "name": name or (preset or {}).get("name", pid),
            "type": type_key,
            "base_url": base_url or (preset or {}).get("base_url", ""),
            "api_key": api_key,
            "default_model": default_model or (preset or {}).get("default_model", ""),
            "protocol": protocol or (preset or {}).get("protocol", "openai_compatible"),
            "desc": (preset or {}).get("desc", ""),
            "created_at": datetime.now().isoformat(),
        }
        with self._lock:
            data = self._read()
            data["providers"].append(provider)
            if activate or not data["active_id"]:
                data["active_id"] = pid
            self._write(data)
        return provider

    def update(self, provider_id: str, fields: dict) -> dict | None:
        with self._lock:
            data = self._read()
            for p in data["providers"]:
                if p["id"] == provider_id:
                    for k, v in fields.items():
                        if v is not None and k in ("name", "base_url", "api_key",
                                                   "default_model", "desc"):
                            p[k] = v
                    self._write(data)
                    return p
            return None

    # ── 获取模型列表 (2026-08-10, 用户要求): 调 provider 的 /models 端点 (OpenAI 兼容) ──

    def fetch_models(self, provider_id: str) -> dict:
        """拉取 provider 支持的真实模型列表 — 调 {base_url}/models (OpenAI 兼容)。

        存到 provider.models (前端 model 下拉用它替代硬编码)。失败 → 返回错误不崩。
        """
        provider = self.get(provider_id)
        if not provider:
            return {"ok": False, "error": f"provider 不存在: {provider_id}"}
        base_url = (provider.get("base_url") or "").rstrip("/")
        api_key = provider.get("api_key") or ""
        if not base_url:
            return {"ok": False, "error": "base_url 为空 (先填服务商地址)"}
        if not api_key:
            return {"ok": False, "error": "api_key 为空 (先填服务商密钥)"}
        url = f"{base_url}/models"
        import json as _json
        import urllib.error
        import urllib.request
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}",
                                                   "User-Agent": "research-agent"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = _json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            return {"ok": False, "error": f"HTTP {e.code}: {body or e.reason}"}
        except Exception as e:
            # 证书链问题 (本地 Windows) → 宽松 SSL 重试
            try:
                import ssl
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
                    data = _json.loads(resp.read().decode("utf-8", errors="replace"))
            except Exception as e2:
                return {"ok": False, "error": f"连接失败: {e2}"}
        # OpenAI 兼容: {"data": [{"id": "...", "object": "model"}]}; 也可能直接是列表
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            models = [m.get("id") for m in data["data"] if isinstance(m, dict) and m.get("id")]
        elif isinstance(data, list):
            models = [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]
        else:
            models = []
        if not models:
            return {"ok": False, "error": "未解析到模型 (响应格式不兼容)", "models": []}
        # 存 provider.models
        with self._lock:
            d = self._read()
            for p in d["providers"]:
                if p["id"] == provider_id:
                    p["models"] = models
            self._write(d)
        return {"ok": True, "models": models, "count": len(models)}

    def delete(self, provider_id: str) -> bool:
        with self._lock:
            data = self._read()
            before = len(data["providers"])
            data["providers"] = [p for p in data["providers"] if p["id"] != provider_id]
            if len(data["providers"]) == before:
                return False
            if data.get("active_id") == provider_id:
                data["active_id"] = data["providers"][0]["id"] if data["providers"] else ""
            self._write(data)
            return True

    def activate(self, provider_id: str) -> bool:
        """切换激活 provider。

        threading.Lock (不可重入) → 死锁 → pytest 卡死。改为直接查 data。
        """
        with self._lock:
            data = self._read()
            if not any(p["id"] == provider_id for p in data["providers"]):
                return False
            data["active_id"] = provider_id
            self._write(data)
            return True

    def presets(self) -> list[dict]:
        return [*PROVIDER_PRESETS, OPCODE_FREE_PRESET]
