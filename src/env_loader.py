"""
零依赖 .env 加载器

项目 root/.env 是 git-ignored 密钥文件 (.gitignore 已含 `.env`)。
铁律: API key 永不进 git / 不进代码。config/providers.yaml 只写 api_key_env 变量名。

只在变量缺失时写入 os.environ，不覆盖调用方显式设置的值。

✅ 2026-08-05 增强: .env 缺 DEEPSEEK_API_KEY 时回退读 OpenCode auth.json
  (用户 key 存在 ~/.config/opencode/auth.json 的 "deepseek"/"deepseek_" provider, 2026-08-05 实测)。
  避免把同一 key 复制进 .env 造成双源漂移 — 以 auth.json 为唯一密钥源。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env(base_path: str | Path | None = None) -> dict[str, str]:
    """加载 root/.env 到 os.environ（已存在的变量不覆盖）。

    DEEPSEEK_API_KEY 缺失 → 回退读 OpenCode auth.json (deepseek provider key)。

    Returns:
        dict — 实际生效的 {变量名: 值}
    """
    root = Path(base_path).resolve() if base_path else _PROJECT_ROOT
    env_file = root / ".env"
    loaded: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key:
                continue
            if key not in os.environ:
                os.environ[key] = value
            loaded[key] = os.environ[key]

    # 2026-08-05: DeepSeek key 回退 — auth.json 是唯一密钥源 (用户 key 所在)
    if not os.environ.get("DEEPSEEK_API_KEY"):
        key = _deepseek_key_from_opencode_auth()
        if key:
            os.environ["DEEPSEEK_API_KEY"] = key
            loaded["DEEPSEEK_API_KEY"] = key
    return loaded


def _deepseek_key_from_opencode_auth() -> str | None:
    """读 OpenCode auth.json 的 DeepSeek key (deepseek / deepseek_ provider)。"""
    candidates = [
        Path.home() / ".config" / "opencode" / "auth.json",   # Linux/macOS
        Path.home() / ".local" / "share" / "opencode" / "auth.json",  # OpenCode 全局
        Path(os.environ.get("APPDATA", "")) / "opencode" / "auth.json",  # Windows APPDATA
        Path(os.environ.get("LOCALAPPDATA", "")) / "opencode" / "auth.json",
    ]
    for p in candidates:
        try:
            if not p.exists():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            for prov in ("deepseek_", "deepseek", "opencode"):
                entry = data.get(prov) if isinstance(data, dict) else None
                if isinstance(entry, dict) and entry.get("type") == "api":
                    key = str(entry.get("key") or "").strip()
                    if key:
                        return key
        except (OSError, json.JSONDecodeError):
            continue
    return None
