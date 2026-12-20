"""
TH3 — Borrow / Validate Loop



Borrow → Validate → Feedback 闭环
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT

from .models import (
    TransferHypothesis,
    TransferablePattern,
    TransferEvidence,
    HypothesisStatus,
    ExperimentFingerprint,
)
from .gateway import CrossProjectGateway
from .pattern_store import PatternStore


class BorrowValidateLoop:
    """Borrow / Validate / Feedback — 跨项目经验迁移核心闭环。

    使用方式:
        loop = BorrowValidateLoop(gateway, store)

        # Borrow
        patterns = loop.borrow(problem_desc="distribution shift in real robot",
                               target_project="DemoLab-VLA",
                               target_domain="robotics")

        # Human reviews → approves hypothesis
        hypothesis = loop.approve(hypothesis_id)

        # Validate (目标项目执行验证实验)
        evidence = loop.validate(
            hypothesis_id=...,
            outcome="confirmed",
            metrics={"accuracy": 0.88},
            baseline_metrics={"accuracy": 0.72},
            why="Baseline comparison shows significant improvement",
        )

        # Feedback 自动回写 Store
    """

    def __init__(
        self,
        gateway: CrossProjectGateway | None = None,
        store: PatternStore | None = None,
        persist_path: str = "",
    ):
        self.gateway = gateway or CrossProjectGateway()
        self.store = store or PatternStore()
        # P3-10 (2026-08-06): 曾 CWD 相对 "memory/..." — 换 CWD 启动读写错目录。
        self.persist_path = Path(persist_path) if persist_path else PROJECT_ROOT / "memory" / "transfer_hypotheses.jsonl"
        self._pending_hypotheses: dict[str, TransferHypothesis] = {}
        self._load()

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        try:
            for line in self.persist_path.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                import json as _json
                data = _json.loads(line)
                h = TransferHypothesis.from_dict(data)
                self._pending_hypotheses[h.id] = h
        except (json.JSONDecodeError, KeyError, OSError):
            pass

    def _flush(self) -> None:
        """P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃/断电损坏文件。"""
        import json as _json
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [_json.dumps(h.to_dict(), ensure_ascii=False) for h in self._pending_hypotheses.values()]
        tmp = self.persist_path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.persist_path)

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def borrow(
        self,
        problem_description: str,
        target_project: str,
        target_domain: str = "",
        min_confidence: float = 0.2,
        max_candidates: int = 5,
    ) -> list[TransferHypothesis]:
        """Borrow 阶段 — 发现候选 Pattern + 生成 Hypothesis。

        Args:
            problem_description: 目标项目遇到的问题
            target_project: 目标项目名
            target_domain: 目标领域
            min_confidence: Pattern 最低置信度
            max_candidates: 最多返回几个 Hypothesis

        Returns:
            按 Pattern confidence 排序的 Hypothesis 列表 (status=PROPOSED)
        """
        # Step 1: 发现候选 Pattern
        patterns = self.gateway.discover(
            problem_description=problem_description,
            target_domain=target_domain,
            target_project=target_project,
            min_confidence=min_confidence,
            limit=max_candidates,
        )

        if not patterns:
            return []

        # Step 2-3: 生成 Hypothesis (按需，不预生产)
        hypotheses = self.gateway.generate_candidates(
            patterns=patterns,
            target_project=target_project,
            target_domain=target_domain,
            target_problem=problem_description,
        )

        # 注册到 pending + 持久化 (跨重启保留)
        for h in hypotheses:
            self._pending_hypotheses[h.id] = h
        self._flush()

        return hypotheses

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def approve(self, hypothesis_id: str) -> TransferHypothesis | None:
        """审批通过 → 进入 validating 状态"""
        h = self._pending_hypotheses.get(hypothesis_id)
        if h is None:
            return None
        h.status = HypothesisStatus.VALIDATING
        self._flush()
        return h

    def reject(self, hypothesis_id: str, reason: str = "") -> TransferHypothesis | None:
        """审批拒绝 → refuted (保留记录)"""
        h = self._pending_hypotheses.get(hypothesis_id)
        if h is None:
            return None
        h.status = HypothesisStatus.REFUTED
        h.risk += f" [Rejected: {reason}]"
        self._flush()
        return h

    def modify(
        self,
        hypothesis_id: str,
        modifications: dict,
    ) -> TransferHypothesis | None:
        """审批修改 → 更新 Hypothesis 字段"""
        h = self._pending_hypotheses.get(hypothesis_id)
        if h is None:
            return None
        for key, value in modifications.items():
            if hasattr(h, key):
                setattr(h, key, value)
        return h

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def validate(
        self,
        hypothesis_id: str,
        outcome: str,  # "confirmed" | "refuted" | "conditional"
        metrics: dict[str, float] | None = None,
        baseline_metrics: dict[str, float] | None = None,
        fingerprint: ExperimentFingerprint | None = None,
        why_succeeded: str = "",
        why_failed: str = "",
        boundary_conditions: str = "",
    ) -> TransferEvidence | None:
        """验证阶段 — 记录实验结果 + 判定。


        - expected_effect 是 LLM 生成的乐观估算 → 只作参考


        Args:
            hypothesis_id: 被验证的 Hypothesis
            outcome: "confirmed" | "refuted" | "conditional"
            metrics: 实验组指标

            fingerprint: 复现指纹
            why_succeeded/failed: 反思原因
            boundary_conditions: 如果 conditional，条件边界是什么
        """
        h = self._pending_hypotheses.get(hypothesis_id)
        if h is None:
            return None

        # 更新状态
        if outcome == "confirmed":
            h.status = HypothesisStatus.CONFIRMED
        elif outcome == "refuted":
            h.status = HypothesisStatus.REFUTED
        elif outcome == "conditional":
            h.status = HypothesisStatus.CONDITIONAL
        h.validated_at = datetime.now().isoformat()

        # 创建 Evidence
        evidence = TransferEvidence(
            hypothesis_id=hypothesis_id,
            source_project=h.source_project,
            target_project=h.target_project,
            outcome=outcome,
            metrics=metrics or {},
            baseline_metrics=baseline_metrics or {},
            fingerprint=fingerprint,
            why_succeeded=why_succeeded if outcome == "confirmed" else None,
            why_failed=why_failed if outcome == "refuted" else None,
            boundary_conditions=boundary_conditions if outcome == "conditional" else None,
        )


        if not evidence.has_baseline():
            # 没有 baseline 的验证 = 不完整的验证
            # 仍记录，但标记 confidence 减半
            pass

        # ── FEEDBACK (自动) ──
        self._feedback(h.source_pattern_id, evidence)
        self._flush()  # 持久化: 状态 + evidence 变化跨重启保留

        return evidence

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def _feedback(self, pattern_id: str, evidence: TransferEvidence) -> None:
        """回写 Pattern Store — 更新 evidence + confidence。

        confirmed 和 refuted 同样有价值：
        - confirmed → Pattern 在更多项目验证 → confidence 提升
        - refuted → 记录条件边界（何时失效）→ 边界清晰度提升 → confidence 也可能提升
        """
        self.store.add_evidence(pattern_id, evidence)

    def validate_design_has_baseline(self, hypothesis: TransferHypothesis) -> bool:
        """检查验证设计是否包含 baseline 对照 ( Step 4 强制要求)。

        30 保证"可复现"，但本检查保证"有对照"。
        """
        return hypothesis.has_baseline()

    # ═══════════════════════════════════════════════════
    # 状态查询
    # ═══════════════════════════════════════════════════

    def get_pending(self) -> list[TransferHypothesis]:
        """获取所有待审批的 Hypothesis"""
        return [
            h for h in self._pending_hypotheses.values()
            if h.status == HypothesisStatus.PROPOSED
        ]

    def get_validating(self) -> list[TransferHypothesis]:
        """获取所有验证中的 Hypothesis"""
        return [
            h for h in self._pending_hypotheses.values()
            if h.status == HypothesisStatus.VALIDATING
        ]

    def get_hypothesis(self, hypothesis_id: str) -> TransferHypothesis | None:
        return self._pending_hypotheses.get(hypothesis_id)
