"""
TH4 — Transferable Pattern Store



存储 + 查询 TransferablePattern
按 problem_type + domain + solution_family 匹配 Top-K
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import TransferablePattern, TransferEvidence


class PatternStore:
    """Transferable Pattern Store — 跨项目经验存储。

    存储位置: memory/transfer_patterns.jsonl
    查询接口: 按 problem_type + domain 匹配 Top-K

    环境级组件 — 与 Registry/EventBus 同级，只存"摘要+fingerprint+证据"

    """

    def __init__(self, store_path: str = "memory/transfer_patterns.jsonl"):
        self.store_path = Path(store_path)
        self._cache: dict[str, TransferablePattern] = {}
        self._index: dict[str, list[str]] = {}  # problem_type → [pattern_id, ...]

    # ═══════════════════════════════════════════════════
    # CRUD
    # ═══════════════════════════════════════════════════

    def save(self, pattern: TransferablePattern) -> None:
        """保存或更新 Pattern"""
        self._cache[pattern.id] = pattern
        # 更新索引
        key = pattern.problem_type
        if key not in self._index:
            self._index[key] = []
        if pattern.id not in self._index[key]:
            self._index[key].append(pattern.id)
        self._flush()

    def get(self, pattern_id: str) -> TransferablePattern | None:
        self._load()
        return self._cache.get(pattern_id)

    def list_all(self) -> list[TransferablePattern]:
        self._load()
        return list(self._cache.values())

    def delete(self, pattern_id: str) -> None:
        self._cache.pop(pattern_id, None)
        for ids in self._index.values():
            if pattern_id in ids:
                ids.remove(pattern_id)
        self._flush()

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def query(
        self,
        problem_type: str = "",
        domain: str = "",
        solution_family: str = "",
        min_confidence: float = 0.0,
        limit: int = 10,
    ) -> list[TransferablePattern]:
        """按 problem_type + domain + solution_family 匹配 Top-K。

        这是 Borrow 阶段的核心查询——目标项目遇到问题时调用。
        """
        self._load()

        candidates = list(self._cache.values())

        if problem_type:
            candidates = [p for p in candidates if p.problem_type == problem_type]
        if domain:
            candidates = [p for p in candidates if p.domain == domain]
        if solution_family:
            candidates = [p for p in candidates if p.solution_family == solution_family]
        if min_confidence > 0:
            candidates = [p for p in candidates if p.confidence >= min_confidence]

        # 按 confidence 降序
        candidates.sort(key=lambda p: p.confidence, reverse=True)
        return candidates[:limit]

    def query_by_text(
        self,
        query_text: str,
        limit: int = 10,
    ) -> list[TransferablePattern]:
        """全文搜索 Pattern — 在 name/description/mechanism 中匹配关键词"""
        self._load()
        query_lower = query_text.lower()
        keywords = query_lower.split()

        scored: list[tuple[TransferablePattern, int]] = []
        for p in self._cache.values():
            text = f"{p.name} {p.description} {p.mechanism}".lower()
            score = sum(1 for kw in keywords if kw in text)
            if score > 0:
                scored.append((p, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [p for p, _ in scored[:limit]]

    def query_by_project(self, project_name: str) -> list[TransferablePattern]:
        """查询某项目相关的所有 Pattern"""
        self._load()
        return [
            p for p in self._cache.values()
            if project_name in p.source_projects or project_name in p.validated_in
        ]

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def register_candidate(
        self,
        pattern: TransferablePattern,
    ) -> None:
        """登记候选 Pattern（"推"只到这里）。

        不生成假设——假设在目标项目遇到问题时现场生成 ("拉"模型)。
        """
        self.save(pattern)

    # ═══════════════════════════════════════════════════
    # Evidence 累积 (TH5)
    # ═══════════════════════════════════════════════════

    def add_evidence(
        self,
        pattern_id: str,
        evidence: TransferEvidence,
    ) -> bool:
        """为 Pattern 添加验证证据 → 自动更新 confidence。

        这是 Feedback 阶段的核心操作。
        """
        pattern = self.get(pattern_id)
        if pattern is None:
            return False

        pattern.add_evidence(evidence)
        self.save(pattern)
        return True

    # ═══════════════════════════════════════════════════
    # 持久化
    # ═══════════════════════════════════════════════════

    def _load(self) -> None:
        """从 JSONL 文件加载全部 Pattern"""
        if self._cache:
            return  # 已加载

        if not self.store_path.exists():
            return

        try:
            for line in self.store_path.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                data = json.loads(line)
                pattern = self._deserialize(data)
                self._cache[pattern.id] = pattern
                key = pattern.problem_type
                if key not in self._index:
                    self._index[key] = []
                if pattern.id not in self._index[key]:
                    self._index[key].append(pattern.id)
        except (json.JSONDecodeError, OSError):
            pass

    def _flush(self) -> None:
        """写回 JSONL 文件"""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for p in self._cache.values():
            lines.append(json.dumps(p.to_dict(), ensure_ascii=False))
        self.store_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _deserialize(self, data: dict) -> TransferablePattern:
        """从 dict 反序列化 (还原嵌套对象: evidence + fingerprint)"""
        from .models import PatternMaturity, Condition, TransferEvidence, ExperimentFingerprint

        conditions = []
        for c in data.get("conditions", []):
            conditions.append(Condition(
                field=c.get("field", ""),
                operator=c.get("operator", "eq"),
                value=c.get("value"),
                effect=c.get("effect", "neutral"),
                evidence_count=c.get("evidence_count", 0),
            ))


        evidence = []
        for e in data.get("evidence", []):
            fp = None
            if e.get("fingerprint"):
                fp = ExperimentFingerprint(
                    code_hash=e["fingerprint"].get("code_hash", ""),
                    data_hash=e["fingerprint"].get("data_hash", ""),
                    param_hash=e["fingerprint"].get("param_hash", ""),
                )
            evidence.append(TransferEvidence(
                hypothesis_id=e.get("hypothesis_id", ""),
                source_project=e.get("source_project", ""),
                target_project=e.get("target_project", ""),
                outcome=e.get("outcome", ""),
                metrics=e.get("metrics", {}) or {},
                baseline_metrics=e.get("baseline_metrics", {}) or {},
                fingerprint=fp,
                why_succeeded=e.get("why_succeeded"),
                why_failed=e.get("why_failed"),
                boundary_conditions=e.get("boundary_conditions"),
                timestamp=e.get("timestamp", ""),
            ))

        maturity_str = data.get("maturity", "tentative")
        try:
            maturity = PatternMaturity(maturity_str)
        except ValueError:
            maturity = PatternMaturity.TENTATIVE

        return TransferablePattern(
            id=data.get("id", ""),
            name=data.get("name", ""),
            domain=data.get("domain", ""),
            problem_type=data.get("problem_type", ""),
            solution_family=data.get("solution_family", ""),
            description=data.get("description", ""),
            mechanism=data.get("mechanism", ""),
            evidence=evidence,
            conditions=conditions,
            confidence=data.get("confidence", 0.3),
            source_projects=data.get("source_projects", []),
            validated_in=data.get("validated_in", []),
            maturity=maturity,
            created_at=data.get("created_at", ""),
        )
