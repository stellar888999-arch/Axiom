"""
T2 — ProviderRegistry: 可插拔后端解析

从 config/providers.yaml 加载 Provider 配置，
提供 resolve() → 获取后端，含熔断降级链。


  一切外部 API 走 Provider 层，代码零硬编码。
  换服务商 = 只改 providers.yaml，不动代码。
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass
class ProviderConfig:
    """单个 Provider 的配置"""
    name: str
    type: str                      # "openai_compatible" | "custom" | "local"
    base_url: str = ""
    api_key_env: str = ""
    api_key: str = ""              # 运行时解析后的实际 key
    model: str = ""
    options: dict = field(default_factory=dict)
    fallback: list[str] = field(default_factory=list)  # 降级链

    def resolve_api_key(self) -> str:
        """从环境变量或直接值解析 API key"""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            # .env 兜底加载 (git-ignored 密钥文件)
            from src.env_loader import load_env

            load_env()
            return os.environ.get(self.api_key_env, "")
        return ""

    def get_model(self) -> str:
        return self.model or self.options.get("model", "")

    @property
    def supports_fallback(self) -> bool:
        return len(self.fallback) > 0


# ═══════════════════════════════════════════════════════════════
# ProviderRegistry
# ═══════════════════════════════════════════════════════════════

class ProviderRegistry:
    """Provider 注册表 — 配置驱动的后端解析。

    使用方式:
        ProviderRegistry.load()                    # 启动时加载 providers.yaml
        config = ProviderRegistry.resolve("vision")  # 获取视觉 provider
        if not config.is_available():
            config = ProviderRegistry.resolve_fallback("vision")  # 降级
    """

    _providers: dict[str, ProviderConfig] = {}
    _loaded: bool = False
    # P3-10 (2026-08-06): 曾 CWD 相对 "config/providers.yaml" — 换 CWD 启动读不到配置。
    _config_path: str = str(PROJECT_ROOT / "config/providers.yaml")

    # ═══════════════════════════════════════════════════
    # 加载
    # ═══════════════════════════════════════════════════

    @classmethod
    def load(cls, config_path: str | None = None) -> None:
        """从 providers.yaml 加载全部 Provider 配置"""
        if config_path:
            cls._config_path = config_path

        path = Path(cls._config_path)
        if not path.exists():
            logger.warning(f"Provider config not found: {path}. Using defaults.")
            cls._load_defaults()
            cls._loaded = True
            return

        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except ImportError:
            # 无 PyYAML: 尝试手动解析 (简化版)
            logger.warning("PyYAML not available, using fallback JSON parser")
            data = cls._parse_yaml_simple(path)
        except Exception as e:
            logger.error(f"Failed to load providers.yaml: {e}")
            cls._load_defaults()
            cls._loaded = True
            return

        if not isinstance(data, dict):
            logger.error("providers.yaml is not a valid mapping")
            cls._load_defaults()
            cls._loaded = True
            return

        for name, cfg in data.items():
            if not isinstance(cfg, dict):
                continue
            provider = ProviderConfig(
                name=name,
                type=cfg.get("type", "local"),
                base_url=cfg.get("base_url", ""),
                api_key_env=cfg.get("api_key_env", ""),
                model=cfg.get("model", ""),
                options=cfg.get("options", {}),
                fallback=cfg.get("fallback", []),
            )
            provider.api_key = provider.resolve_api_key()
            cls._providers[name] = provider

        cls._loaded = True
        logger.info(f"Loaded {len(cls._providers)} providers from {path}")

    @classmethod
    def _parse_yaml_simple(cls, path: Path) -> dict:
        """无 PyYAML 时的简化 YAML 解析 (仅支持基本格式)"""
        import re
        data = {}
        current_section = None
        current_dict = None

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.rstrip()
                if not stripped or stripped.startswith("#"):
                    continue

                # 顶级 key: "vision:"
                m = re.match(r'^(\w[\w_-]*):\s*$', stripped)
                if m and not stripped.startswith(" "):
                    current_section = m.group(1)
                    current_dict = {}
                    data[current_section] = current_dict
                    continue

                # 子 key: "  type: value"
                m = re.match(r'^\s+(\w[\w_-]*):\s*(.*?)\s*$', stripped)
                if m and current_dict is not None:
                    key = m.group(1)
                    val = m.group(2).strip('"').strip("'").strip()
                    if val == "[]":
                        val = []
                    elif val.startswith("[") and val.endswith("]"):
                        val = [v.strip().strip('"').strip("'") for v in val[1:-1].split(",")]
                    current_dict[key] = val

        return data

    @classmethod
    def _load_defaults(cls) -> None:
        """加载内置默认 Provider (确保基本功能可用)"""
        cls._providers["deepseek"] = ProviderConfig(
            name="deepseek", type="openai_compatible",
            base_url="https://api.deepseek.com",
            api_key_env="DEEPSEEK_API_KEY", model="deepseek-v4-pro",
        )
        cls._providers["deepseek_flash"] = ProviderConfig(
            name="deepseek_flash", type="openai_compatible",
            base_url="https://api.deepseek.com",
            api_key_env="DEEPSEEK_API_KEY", model="deepseek-flash",
        )

    # ═══════════════════════════════════════════════════
    # 解析
    # ═══════════════════════════════════════════════════

    @classmethod
    def resolve(cls, name: str) -> ProviderConfig | None:
        """获取指定名称的 Provider 配置"""
        if not cls._loaded:
            cls.load()
        return cls._providers.get(name)

    @classmethod
    def resolve_fallback(cls, name: str) -> ProviderConfig | None:
        """按降级链获取下一个可用的 Provider。

        链式降级: default → fallback[0] → fallback[1] → ... → None
        用于: 主 Provider 不可用 (API 挂了/额度用完) 时自动降级。
        """
        primary = cls.resolve(name)
        if primary is None:
            return None

        # 如果主 Provider 配置了 API key，视为可用
        if primary.resolve_api_key():
            return primary

        # 沿降级链查找
        for fb_name in primary.fallback:
            fb = cls.resolve(fb_name)
            if fb and fb.resolve_api_key():
                logger.info(f"Provider '{name}' → fallback to '{fb_name}'")
                return fb

        # 所有降级都不可用 → 返回主配置 (让调用方决定)
        return primary

    @classmethod
    def is_available(cls, name: str) -> bool:
        """检查 Provider 是否可用 (API key 已配置)"""
        provider = cls.resolve(name)
        if provider is None:
            return False
        if provider.type == "local":
            return True
        return bool(provider.resolve_api_key())

    @classmethod
    def list_providers(cls) -> list[str]:
        """列出所有已加载的 Provider 名称"""
        if not cls._loaded:
            cls.load()
        return list(cls._providers.keys())

    @classmethod
    def get_base_url(cls, name: str) -> str:
        """快捷方法: 获取 provider 的 base_url"""
        provider = cls.resolve(name)
        return provider.base_url if provider else ""

    @classmethod
    def get_api_key(cls, name: str) -> str:
        """快捷方法: 获取 provider 的 API key"""
        provider = cls.resolve(name)
        return provider.resolve_api_key() if provider else ""

    @classmethod
    def reload(cls) -> None:
        """重新加载配置 (配置文件修改后调用)"""
        cls._providers.clear()
        cls._loaded = False
        cls.load()
