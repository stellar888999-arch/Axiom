"""
TH2 — Cross Project Memory Gateway



Hypothesis Generate Agent — 按需生成 Transfer Hypothesis（拉模型）
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any

from .models import (
    TransferHypothesis,
    TransferablePattern,
    HypothesisStatus,
)
from .pattern_store import PatternStore

logger = logging.getLogger(__name__)


class CrossProjectGateway:
    """跨项目 Memory Gateway — 环境级组件。

    职责:
    1. Pattern Discovery (按需查询候选索引)
    2. Hypothesis Generation (现场生成，不预生产)
    3. 登记候选 Pattern (推模型只到这里)


    - Agent B 遇到问题 Q → 查询索引 → 有候选才生成假设
    - 不提前生产没人消费的假设
    """

    def __init__(self, store: PatternStore | None = None, service=None):
        self.store = store or PatternStore()

        # 可用 → 现场生成五要素；无 key / 调用失败 → 回退规则模板（不阻塞 Borrow 流）。
        self._service = service  # DeepSeekService | None（懒加载）

    def _llm_service(self):
        if self._service is not None:
            return self._service
        try:
            from src.deepseek.service import DeepSeekService
            # 38 C2: model_hint 参与真实选模型 — 规格 33 假设生成用 Main Planner/Pro
            self._service = DeepSeekService(model="deepseek-v4-pro")
        except Exception:
            self._service = None
        return self._service

    # ═══════════════════════════════════════════════════
    # Pattern Discovery (Step 1)
    # ═══════════════════════════════════════════════════

    def discover(
        self,
        problem_description: str,
        target_domain: str = "",
        target_project: str = "",
        min_confidence: float = 0.2,
        limit: int = 10,
    ) -> list[TransferablePattern]:
        """查询候选 Pattern — 按 problem_type + domain + 文本匹配。

        Args:
            problem_description: 目标项目遇到的问题描述
            target_domain: 目标领域
            target_project: 目标项目名
            min_confidence: 最低置信度阈值
            limit: 最多返回候选数
        """
        # 多方查询: 按 problem_type + domain 精确匹配 + 全文搜索
        candidates: dict[str, TransferablePattern] = {}

        # 方式 1: 全文搜索
        text_matches = self.store.query_by_text(problem_description, limit=limit)
        for p in text_matches:
            if p.confidence >= min_confidence:
                candidates[p.id] = p

        # 方式 2: 按 domain 匹配
        if target_domain:
            domain_matches = self.store.query(domain=target_domain, limit=limit)
            for p in domain_matches:
                if p.confidence >= min_confidence:
                    candidates[p.id] = p

        # 按 confidence 排序
        result = sorted(candidates.values(), key=lambda p: p.confidence, reverse=True)
        return result[:limit]

    # ═══════════════════════════════════════════════════
    # Hypothesis Generation (Step 2)
    # ═══════════════════════════════════════════════════

    def generate_hypothesis(
        self,
        source_pattern: TransferablePattern,
        target_project: str,
        target_domain: str,
        target_problem: str = "",
        target_agent: str = "",
    ) -> TransferHypothesis:
        """从候选 Pattern 生成 Transfer Hypothesis。


        - LLM 生成的 reason 低信任
        - 真伪完全交给带对照的验证

        Args:
            source_pattern: 来源 Pattern
            target_project: 目标项目
            target_domain: 目标领域
            target_problem: 目标项目遇到的具体问题
            target_agent: 目标 Agent 名
        """
        hypothesis_id = f"TH-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"


        llm_fields = self._llm_hypothesis_fields(
            source_pattern, target_project, target_domain, target_problem)
        if llm_fields is not None:
            logger.info("TH2: LLM 生成五要素 for %s → %s",
                        source_pattern.id, target_project)
            return self._build_hypothesis(
                hypothesis_id, source_pattern, target_project, target_domain,
                target_problem, **llm_fields)

        # ── 回退: 规则模板生成 (占位实现，无 key/LLM 失败时) ──
        source_desc = source_pattern.description
        mechanism = source_pattern.mechanism

        target_app = (
            f"Apply '{source_pattern.name}' to {target_project}: "
            f"use {source_pattern.solution_family} approach to address "
            f"{target_problem or 'similar problem'} in {target_domain}"
        )

        reason = (
            f"Both source ({', '.join(source_pattern.source_projects)}) "
            f"and target ({target_project}) face {source_pattern.problem_type}. "
            f"Mechanism: {mechanism}. "
            f"[⚠️ This is a HYPOTHESIS — validity depends on verification, not reasoning.]"
        )

        expected = (
            f"Expected improvement in {target_domain} metrics "
            f"similar to patterns validated in {len(source_pattern.validated_in)} projects. "
            f"Confidence from Pattern Store: {source_pattern.confidence:.0%}"
        )

        risk = (
            f"May fail if {target_domain} differs fundamentally from source domains "
            f"({', '.join(source_pattern.source_projects)}) in {source_pattern.problem_type}. "
            f"Check conditions: {len(source_pattern.conditions)} known boundary conditions."
        )

        return self._build_hypothesis(
            hypothesis_id, source_pattern, target_project, target_domain,
            target_problem, source_pattern_text=source_desc,
            target_application=target_app, reason=reason,
            expected_effect=expected, risk=risk)

    def _build_hypothesis(self, hypothesis_id: str, source_pattern: TransferablePattern,
                          target_project: str, target_domain: str, target_problem: str,
                          source_pattern_text: str, target_application: str,
                          reason: str, expected_effect: str, risk: str) -> TransferHypothesis:
        """组装 TransferHypothesis — 验证条件从 Pattern conditions 派生（LLM/模板共用）。"""
        validation_criteria = []
        for cond in source_pattern.conditions:
            validation_criteria.append({
                "field": cond.field,
                "condition": f"{cond.field} {cond.operator} {cond.value}",
                "effect": cond.effect,
            })

        return TransferHypothesis(
            id=hypothesis_id,
            source_project=source_pattern.source_projects[0] if source_pattern.source_projects else "unknown",
            source_pattern_id=source_pattern.id,
            target_project=target_project,
            target_domain=target_domain,
            source_pattern=source_pattern_text or source_pattern.description,
            target_application=target_application,
            reason=reason,
            expected_effect=expected_effect,
            risk=risk,
            validation_criteria=validation_criteria,
            status=HypothesisStatus.PROPOSED,
        )

    def _llm_hypothesis_fields(self, source_pattern: TransferablePattern,
                               target_project: str, target_domain: str,
                               target_problem: str) -> dict | None:
        """用 DeepSeek 现场生成五要素（38 A4）。不可用/失败 → None（调用方回退模板）。"""
        svc = self._llm_service()
        if svc is None or not svc.available():
            return None
        try:
            from src.model_adapter.base import ModelMessage
            prompt = self._build_hypothesis_prompt(
                source_pattern, target_project, target_domain, target_problem)
            resp = svc.complete(
                [ModelMessage(role="user", content=prompt)],
                temperature=0.7, max_tokens=1000,
            )
            parsed = self._parse_hypothesis_fields(resp.content)
            if parsed is None:
                return None
            # 五要素里的 source_pattern 是文本字段 → 改名避免与 Pattern 对象参数撞名
            parsed["source_pattern_text"] = parsed.pop("source_pattern")
            return parsed
        except Exception as exc:
            logger.warning("TH2 LLM 生成假设失败, 回退模板: %s", exc)
            return None

    @staticmethod
    def _build_hypothesis_prompt(source_pattern: TransferablePattern,
                                 target_project: str, target_domain: str,
                                 target_problem: str) -> str:
        """构造五要素生成 prompt — 来源 Pattern + 目标上下文。"""
        conds = "; ".join(
            f"{c.field} {c.operator} {c.value}" for c in source_pattern.conditions
        ) or "无"
        return (
            "你是跨项目经验迁移顾问。基于来源 Pattern 与目标项目，生成迁移假设的五要素。\n"
            "⚠️ reason 是'为什么可能有效'的待验证假设，不是论证 — 必须诚实标注不确定性。\n"
            "来源 Pattern:\n"
            f"- name: {source_pattern.name}\n"
            f"- description: {source_pattern.description}\n"
            f"- mechanism: {source_pattern.mechanism}\n"
            f"- problem_type: {source_pattern.problem_type}\n"
            f"- solution_family: {source_pattern.solution_family}\n"
            f"- source_projects: {', '.join(source_pattern.source_projects)}\n"
            f"- confidence: {source_pattern.confidence:.0%}\n"
            f"- boundary_conditions: {conds}\n"
            f"目标项目: {target_project}\n"
            f"目标领域: {target_domain}\n"
            f"目标问题: {target_problem or '(未明确)'}\n"
            "只输出一行 JSON:\n"
            '{"source_pattern": "来源经验一句话", "target_application": "在目标项目怎么用", '
            '"reason": "为什么可能有效(待验证)", "expected_effect": "可量化的预期效果", '
            '"risk": "可能失效的条件"}'
        )

    @staticmethod
    def _parse_hypothesis_fields(content: str) -> dict | None:
        """从 LLM 输出解析五要素 — 优先 JSON，失败返回 None。"""
        text = (content or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if not (0 <= start < end):
            return None
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
        fields = ["source_pattern", "target_application", "reason",
                  "expected_effect", "risk"]
        if not all(isinstance(data.get(f), str) and data.get(f) for f in fields):
            return None
        return {f: data[f].strip() for f in fields}

    def generate_candidates(
        self,
        patterns: list[TransferablePattern],
        target_project: str,
        target_domain: str,
        target_problem: str = "",
    ) -> list[TransferHypothesis]:
        """批量生成 Hypothesis 候选 (每个 Pattern 一个假设)"""
        return [
            self.generate_hypothesis(p, target_project, target_domain, target_problem)
            for p in patterns
        ]

    # ═══════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════

    def register_pattern(
        self,
        name: str,
        domain: str,
        problem_type: str,
        solution_family: str,
        description: str,
        mechanism: str,
        source_project: str,
    ) -> TransferablePattern:
        """登记经验到候选索引（"推"模型只到这里）。

        当项目 Agent 完成子任务、产出 generalizable 经验时调用。
        只登记，不生成假设。
        """
        pattern = TransferablePattern(
            id=f"TP-{uuid.uuid4().hex[:8]}",
            name=name,
            domain=domain,
            problem_type=problem_type,
            solution_family=solution_family,
            description=description,
            mechanism=mechanism,
            source_projects=[source_project],
        )
        self.store.register_candidate(pattern)
        return pattern
