"""
P3: 项目根路径 — 统一 CWD 相对路径系统性脆弱问题 (47 §跨切面主题 2)

所有 `Path("state/...")` / `Path("config/...")` 等 CWD 相对路径
统一替换为 `PROJECT_ROOT / "state/..."`，无论从哪个目录启动都不漂移。

用法:
    from src.paths import PROJECT_ROOT
    db = PROJECT_ROOT / "state/agent_registry.db"
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
