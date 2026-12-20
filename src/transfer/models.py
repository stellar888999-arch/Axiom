"""
TH1 — Transfer Hypothesis 数据模型



五要素 + 状态机 + Evidence + Condition
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


# ═══════════════════════════════════════════════════════
# 状态枚举
# ═══════════════════════════════════════════════════════

class HypothesisStatus(Enum):
    PROPOSED = "proposed"         # 已生成，待审批
    VALIDATING = "validating"     # 审批通过，验证中
    CONFIRMED = "confirmed"       # 验证通过
    REFUTED = "refuted"           # 验证失败 (同样有价值！)
    CONDITIONAL = "conditional"   # 部分成立，带条件边界


class PatternMaturity(Enum):
    TENTATIVE = "tentative"       # 1-2 次验证
    ESTABLISHED = "established"   # 3-5 次跨领域验证
    PRINCIPLE = "principle"       # 5+ 次验证，条件边界清晰


# ═══════════════════════════════════════════════════════
# 实验指纹 (30_DATA_REPRODUCIBILITY.md)
# ═══════════════════════════════════════════════════════

@dataclass
class ExperimentFingerprint:
    """实验三对齐指纹 — 确保验证可复现"""
    code_hash: str = ""       # git commit SHA
    data_hash: str = ""       # 数据集版本 hash
    param_hash: str = ""      # 超参/config hash

    def to_dict(self) -> dict:
        return {
            "code_hash": self.code_hash,
            "data_hash": self.data_hash,
            "param_hash": self.param_hash,
        }

    @classmethod
    def compute(cls, code_ref: str, data_ref: str, params: dict) -> "ExperimentFingerprint":
        """从引用计算指纹"""
        import json
        return cls(
            code_hash=hashlib.sha256(code_ref.encode()).hexdigest()[:16],
            data_hash=hashlib.sha256(data_ref.encode()).hexdigest()[:16],
            param_hash=hashlib.sha256(
                json.dumps(params, sort_keys=True).encode()
            ).hexdigest()[:16],
        )


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

@dataclass
class Condition:
    """Pattern 成立的条件边界。

    随着验证次数增加，conditions 越来越精确 → confidence 自然提升。
    """
    field: str          # "data_modality" | "domain_gap" | "model_arch" | ...
    operator: str       # "eq" | "in" | "gt" | "lt" | "neq"
    value: Any          # 阈值或枚举值
    effect: str         # "required" | "blocking" | "neutral"
    evidence_count: int = 0  # 支持此条件的验证次数

    def to_dict(self) -> dict:
        return {
            "field": self.field,
            "operator": self.operator,
            "value": self.value,
            "effect": self.effect,
            "evidence_count": self.evidence_count,
        }

    def matches(self, context: dict) -> bool:
        """检查给定 context 是否满足此条件"""
        actual = context.get(self.field)
        if actual is None:
            return self.effect != "required"  # required 条件必须可检查

        if self.operator == "eq":
            return actual == self.value
        elif self.operator == "in":
            return actual in (self.value if isinstance(self.value, list) else [self.value])
        elif self.operator == "gt":
            return isinstance(actual, (int, float)) and actual > self.value
        elif self.operator == "lt":
            return isinstance(actual, (int, float)) and actual < self.value
        elif self.operator == "neq":
            return actual != self.value
        return True


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

@dataclass
class TransferEvidence:
    """单次跨项目验证记录"""
    hypothesis_id: str
    source_project: str
    target_project: str
    outcome: str          # "confirmed" | "refuted" | "conditional"

    # 实验结果
    metrics: dict[str, float] = field(default_factory=dict)
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    fingerprint: ExperimentFingerprint | None = None

    # 反思
    why_succeeded: str | None = None
    why_failed: str | None = None
    boundary_conditions: str | None = None

    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "hypothesis_id": self.hypothesis_id,
            "source_project": self.source_project,
            "target_project": self.target_project,
            "outcome": self.outcome,
            "metrics": self.metrics,
            "baseline_metrics": self.baseline_metrics,
            "fingerprint": self.fingerprint.to_dict() if self.fingerprint else {},
            "why_succeeded": self.why_succeeded,
            "why_failed": self.why_failed,
            "boundary_conditions": self.boundary_conditions,
            "timestamp": self.timestamp,
        }

    def has_baseline(self) -> bool:
        """验证是否包含 baseline 对照 (33  Step 4 强制要求)"""
        return bool(self.baseline_metrics)


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

@dataclass
class TransferHypothesis:
    """跨项目经验迁移假设 — 五要素"""

    id: str
    source_project: str
    source_pattern_id: str

    target_project: str
    target_domain: str

    # 五要素
    source_pattern: str         # 来源经验描述
    target_application: str     # 目标应用方式
    reason: str                 # 为什么可能有效 (⚠️ 待验证，不是论证)
    expected_effect: str        # 量化预测 (仅参考，不作裁决)
    risk: str                   # 失效条件

    # 验证条件
    validation_criteria: list[dict] = field(default_factory=list)
    # [{"metric": "accuracy", "threshold": ">0.85", "baseline": "0.72"}, ...]

    status: HypothesisStatus = HypothesisStatus.PROPOSED
    proposed_at: str = field(default_factory=lambda: datetime.now().isoformat())
    validated_at: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source_project": self.source_project,
            "source_pattern_id": self.source_pattern_id,
            "target_project": self.target_project,
            "target_domain": self.target_domain,
            "source_pattern": self.source_pattern,
            "target_application": self.target_application,
            "reason": self.reason,
            "expected_effect": self.expected_effect,
            "risk": self.risk,
            "validation_criteria": self.validation_criteria,
            "status": self.status.value,
            "proposed_at": self.proposed_at,
            "validated_at": self.validated_at,
        }

    def has_baseline(self) -> bool:
        """验证条件是否包含 baseline (33  A修正 强制要求)"""
        return all("baseline" in c for c in self.validation_criteria)

    @classmethod
    def from_dict(cls, data: dict) -> "TransferHypothesis":
        """从 to_dict 的 dict 反序列化 (持久化恢复用)"""
        try:
            status = HypothesisStatus(data.get("status", "proposed"))
        except ValueError:
            status = HypothesisStatus.PROPOSED
        return cls(
            id=data["id"],
            source_project=data.get("source_project", ""),
            source_pattern_id=data.get("source_pattern_id", ""),
            target_project=data.get("target_project", ""),
            target_domain=data.get("target_domain", ""),
            source_pattern=data.get("source_pattern", ""),
            target_application=data.get("target_application", ""),
            reason=data.get("reason", ""),
            expected_effect=data.get("expected_effect", ""),
            risk=data.get("risk", ""),
            validation_criteria=data.get("validation_criteria", []),
            status=status,
            proposed_at=data.get("proposed_at", ""),
            validated_at=data.get("validated_at"),
        )


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

@dataclass
class TransferablePattern:
    """可迁移的跨项目 Pattern — Pattern Store 的存储单元"""

    id: str                     # "TP-001"
    name: str                   # 人类可读名称
    domain: str                 # "machine_learning" | "robotics" | ...
    problem_type: str           # "distribution_shift" | "data_scarcity" | ...
    solution_family: str        # "data_augmentation" | "arch_change" | ...

    # 核心描述
    description: str
    mechanism: str              # 因果机制 (为什么有效)

    # 证据累积
    evidence: list[TransferEvidence] = field(default_factory=list)
    conditions: list[Condition] = field(default_factory=list)
    confidence: float = 0.3     # 0.0-1.0, 由条件边界清晰度驱动 (非胜负数)

    # 元信息
    source_projects: list[str] = field(default_factory=list)
    validated_in: list[str] = field(default_factory=list)
    maturity: PatternMaturity = PatternMaturity.TENTATIVE
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "domain": self.domain,
            "problem_type": self.problem_type,
            "solution_family": self.solution_family,
            "description": self.description,
            "mechanism": self.mechanism,
            "evidence": [e.to_dict() for e in self.evidence],
            "conditions": [c.to_dict() for c in self.conditions],
            "confidence": self.confidence,
            "source_projects": self.source_projects,
            "validated_in": self.validated_in,
            "maturity": self.maturity.value,
            "created_at": self.created_at,
        }

    def add_evidence(self, evidence: TransferEvidence) -> None:
        """添加验证证据 + 更新 confidence"""
        self.evidence.append(evidence)
        if evidence.target_project not in self.validated_in:
            self.validated_in.append(evidence.target_project)

        # 更新 conditions (从 evidence 中提取条件边界)
        if evidence.outcome == "conditional" and evidence.boundary_conditions:
            self.conditions.append(Condition(
                field="boundary",
                operator="eq",
                value=evidence.boundary_conditions,
                effect="required",
                evidence_count=1,
            ))


        self._update_confidence()
        self._update_maturity()

    def _update_confidence(self) -> None:
        """由条件边界清晰度驱动 confidence ( C修正)

        跨领域验证越多 → conditions 越精确 → 越可信
        不是简单的胜负计分 (+1/-1)
        """
        n_evidence = len(self.evidence)
        n_projects = len(set(e.target_project for e in self.evidence))
        n_conditions = len(self.conditions)

        if n_evidence == 0:
            self.confidence = 0.3
            return

        # 基础分: 验证次数 (快速起步: 1次确认→0.3, 3次→0.5)
        base = 0.3 + 0.2 * min(1.0, (n_evidence - 1) / 4)

        # 跨项目加成: 在不同项目被验证 → 更强证据
        cross_project_bonus = min(0.3, n_projects * 0.1)

        # 条件边界清晰度: conditions 越多 → 边界越清楚 → 越可信
        condition_clarity = min(0.3, n_conditions * 0.05)

        # 负面证据: refuted 不降低 confidence（同样有价值！）
        # 但会通过 conditions 精炼边界

        self.confidence = min(1.0, base + cross_project_bonus + condition_clarity)

    def _update_maturity(self) -> None:
        """按跨项目验证次数更新成熟度"""
        n_projects = len(self.validated_in)
        if n_projects >= 5:
            self.maturity = PatternMaturity.PRINCIPLE
        elif n_projects >= 3:
            self.maturity = PatternMaturity.ESTABLISHED
        else:
            self.maturity = PatternMaturity.TENTATIVE
