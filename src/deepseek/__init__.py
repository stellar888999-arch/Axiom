"""
DeepSeek 适配层

借鉴 Reasonix 的 DeepSeek 适配机制，实现:
- API 协议修正 (reasoning_content 回传、thinking.type、reasoning_effort 映射)
- Prefix Cache 不变式管理 (CacheShapeManager)
- Model Capabilities 矩阵

参考: knowledge_base/20_REASONIX_RESEARCH.md
"""

from .model_capabilities import DeepSeekModel, ModelCapabilities, get_model_capabilities
from .api_adapter import DeepSeekAdapter, DeepSeekConfig, create_deepseek_adapter
from .cache_shape import (
    CacheShapeManager,
    CacheDiagnostics,
    CacheStats,
    PrefixShape,
)
from .service import DeepSeekService, apply_repair

__all__ = [
    "DeepSeekModel",
    "ModelCapabilities",
    "get_model_capabilities",
    "DeepSeekAdapter",
    "DeepSeekConfig",
    "create_deepseek_adapter",
    "CacheShapeManager",
    "CacheDiagnostics",
    "CacheStats",
    "PrefixShape",
    "DeepSeekService",
    "apply_repair",
]
