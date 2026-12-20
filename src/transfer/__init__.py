"""
Transfer Hypothesis — 跨项目经验迁移机制

对应知识库: 33_TRANSFER_HYPOTHESIS.md

Memory as Evolution Network (非 Storage):
- 经验在跨项目流动中被验证、修正、精炼、边界化
- Hypothesis → Validate → Feedback 闭环
- 拉模型: 假设在需要时现场生成，不提前生产
"""

from .models import (
    TransferHypothesis,
    TransferablePattern,
    TransferEvidence,
    Condition,
    HypothesisStatus,
    PatternMaturity,
    ExperimentFingerprint,
)
from .gateway import CrossProjectGateway
from .pattern_store import PatternStore
from .borrow_validate import BorrowValidateLoop

__all__ = [
    "TransferHypothesis",
    "TransferablePattern",
    "TransferEvidence",
    "Condition",
    "HypothesisStatus",
    "PatternMaturity",
    "ExperimentFingerprint",
    "CrossProjectGateway",
    "PatternStore",
    "BorrowValidateLoop",
]
