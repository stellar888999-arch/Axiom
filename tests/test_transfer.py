"""Transfer Hypothesis 测试"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.transfer.models import (
    TransferHypothesis, TransferablePattern, TransferEvidence,
    Condition, HypothesisStatus, PatternMaturity, ExperimentFingerprint,
)
from src.transfer.pattern_store import PatternStore
from src.transfer.gateway import CrossProjectGateway
from src.transfer.borrow_validate import BorrowValidateLoop


class _NoLlmService:
    """不可用的 LLM service — 强制走模板回退（测试确定性，不打真实 API）。"""

    def available(self):
        return False


class _StubLlmService:
    """返回预置五要素 JSON 的假 LLM service。"""

    def __init__(self, content: str):
        self._content = content

    def available(self):
        return True

    def complete(self, messages, tools=None, temperature=0.7, max_tokens=4096, on_chunk=None, on_reasoning=None):
        from src.model_adapter.base import ModelResponse
        return ModelResponse(content=self._content)


def test_hypothesis_five_elements():
    h = TransferHypothesis(
        id="TH-test", source_project="proj_a", source_pattern_id="P001",
        target_project="proj_b", target_domain="robotics",
        source_pattern="data augmentation for robustness",
        target_application="apply to sim2real",
        reason="both face distribution shift",
        expected_effect="+15% robustness",
        risk="may overfit to augmentation params",
    )
    assert h.status == HypothesisStatus.PROPOSED
    assert h.source_project == "proj_a"
    d = h.to_dict()
    assert d["id"] == "TH-test"
    assert d["status"] == "proposed"


def test_pattern_confidence():
    p = TransferablePattern(
        id="TP-001", name="Test Pattern",
        domain="ml", problem_type="shift", solution_family="aug",
        description="desc", mechanism="mech",
    )
    assert p.confidence == 0.3
    assert p.maturity == PatternMaturity.TENTATIVE


def test_condition_matches():
    c = Condition(field="data_modality", operator="eq", value="image", effect="required")
    assert c.matches({"data_modality": "image"}) is True
    assert c.matches({"data_modality": "text"}) is False
    assert c.matches({}) is False  # required but missing


def test_fingerprint_compute():
    fp = ExperimentFingerprint.compute("abc123", "dataset_v2", {"lr": 0.001})
    assert len(fp.code_hash) == 16
    assert len(fp.data_hash) == 16
    assert len(fp.param_hash) == 16
    d = fp.to_dict()
    assert "code_hash" in d


def test_pattern_add_evidence():
    p = TransferablePattern(id="TP-002", name="Test", domain="ml",
                            problem_type="shift", solution_family="aug",
                            description="d", mechanism="m")
    ev = TransferEvidence(
        hypothesis_id="TH-1", source_project="A", target_project="B",
        outcome="confirmed", metrics={"acc": 0.9}, baseline_metrics={"acc": 0.7},
        why_succeeded="it worked",
    )
    p.add_evidence(ev)
    assert len(p.evidence) == 1
    assert p.validated_in == ["B"]
    assert p.confidence > 0.3


def test_evidence_has_baseline():
    ev = TransferEvidence(hypothesis_id="TH-1", source_project="A",
                          target_project="B", outcome="confirmed")
    assert ev.has_baseline() is False
    ev2 = TransferEvidence(hypothesis_id="TH-1", source_project="A",
                           target_project="B", outcome="confirmed",
                           baseline_metrics={"acc": 0.7})
    assert ev2.has_baseline() is True


def test_pattern_store_save_load(tmp_path=None):
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("")
        tmp = f.name
    try:
        store = PatternStore(tmp)
        p = TransferablePattern(id="TP-003", name="Store Test", domain="rl",
                                problem_type="sparse_reward", solution_family="curiosity",
                                description="Use curiosity-driven exploration",
                                mechanism="Intrinsic reward drives exploration",
                                source_projects=["proj_a"])
        store.save(p)
        loaded = store.get("TP-003")
        assert loaded is not None
        assert loaded.name == "Store Test"

        results = store.query(problem_type="sparse_reward")
        assert len(results) >= 1

        results2 = store.query_by_text("curiosity exploration")
        assert len(results2) >= 1
    finally:
        os.unlink(tmp)


def test_pattern_store_evidence_persists():
    """审计修复: evidence 持久化 round-trip — 重启加载不丢验证记录, 后续 flush 不覆盖"""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        tmp = f.name
    try:
        store = PatternStore(tmp)
        p = TransferablePattern(id="TP-EVP", name="Evidence Persist", domain="ml",
                                problem_type="shift", solution_family="aug",
                                description="d", mechanism="m")
        ev = TransferEvidence(
            hypothesis_id="TH-1", source_project="A", target_project="B",
            outcome="confirmed", metrics={"acc": 0.9}, baseline_metrics={"acc": 0.7},
            why_succeeded="works",
            fingerprint=ExperimentFingerprint(code_hash="c1", data_hash="d1", param_hash="p1"),
        )
        p.add_evidence(ev)
        store.save(p)
        assert len(p.evidence) == 1

        # 模拟服务重启: 新实例从文件加载 — evidence 不得丢失
        store2 = PatternStore(tmp)
        loaded = store2.get("TP-EVP")
        assert loaded is not None
        assert len(loaded.evidence) == 1, f"重启后 evidence 丢失: {len(loaded.evidence)}"
        assert loaded.evidence[0].target_project == "B"
        assert loaded.evidence[0].metrics == {"acc": 0.9}
        assert loaded.evidence[0].baseline_metrics == {"acc": 0.7}
        assert loaded.evidence[0].fingerprint is not None
        assert loaded.evidence[0].fingerprint.code_hash == "c1"

        # 再 add_evidence 触发 flush — 原文件 evidence 不得被覆盖丢光
        ev2 = TransferEvidence(hypothesis_id="TH-2", source_project="A", target_project="C",
                               outcome="refuted", why_failed="domain mismatch")
        assert store2.add_evidence("TP-EVP", ev2) is True
        store3 = PatternStore(tmp)
        loaded3 = store3.get("TP-EVP")
        assert len(loaded3.evidence) == 2, f"flush 后 evidence 应为 2, 实际 {len(loaded3.evidence)}"
    finally:
        os.unlink(tmp)


def test_gateway_llm_generates_five_elements():
    """38 A4: LLM 可用 → generate_hypothesis 用 LLM 五要素而非模板"""
    import tempfile, os
    # P2 (2026-08-06): tempfile 隔离 — 曾写生产 memory/
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        tmp = f.name
    try:
        llm_json = (
            '{"source_pattern": "数据增强提升分布泛化", '
            '"target_application": "在 DemoLab 用随机化增强", '
            '"reason": "目标同样面临分布偏移(待验证)", '
            '"expected_effect": "目标域准确率 +10%", '
            '"risk": "若域差距大可能过拟合增强参数"}'
        )
        store = PatternStore(tmp)
        gw = CrossProjectGateway(store, service=_StubLlmService(llm_json))
        p = gw.register_pattern(
            name="Domain Randomization", domain="ml",
            problem_type="distribution_shift", solution_family="aug",
            description="Add noise", mechanism="Broader distribution",
            source_project="proj_a",
        )
        h = gw.generate_hypothesis(p, "target_proj", "ml", "model fails on unseen data")
        # 五要素来自 LLM 而非模板
        assert h.reason == "目标同样面临分布偏移(待验证)"
        assert h.expected_effect == "目标域准确率 +10%"
        assert h.target_application == "在 DemoLab 用随机化增强"
        assert h.status.value == "proposed"
        assert h.source_pattern_id == p.id
    finally:
        os.unlink(tmp)


def test_gateway_hypothesis_falls_back_to_template():
    """38 A4: LLM 不可用 → generate_hypothesis 回退规则模板"""
    import tempfile, os
    # P2 (2026-08-06): tempfile 隔离 — 曾写生产 memory/
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        tmp = f.name
    try:
        store = PatternStore(tmp)
        gw = CrossProjectGateway(store, service=_NoLlmService())
        p = gw.register_pattern(
            name="Domain Randomization", domain="ml",
            problem_type="distribution_shift", solution_family="aug",
            description="Add noise", mechanism="Broader distribution",
            source_project="proj_a",
        )
        h = gw.generate_hypothesis(p, "target_proj", "ml", "model fails")
        assert "Apply 'Domain Randomization' to target_proj" in h.target_application
        assert "HYPOTHESIS" in h.reason
    finally:
        os.unlink(tmp)


def test_parse_hypothesis_fields():
    """38 A4: 五要素 JSON 解析 — 合法/非法"""
    from src.transfer.gateway import CrossProjectGateway
    ok = CrossProjectGateway._parse_hypothesis_fields(
        '{"source_pattern": "a", "target_application": "b", "reason": "c", '
        '"expected_effect": "d", "risk": "e"}'
    )
    assert ok == {"source_pattern": "a", "target_application": "b", "reason": "c",
                  "expected_effect": "d", "risk": "e"}
    assert CrossProjectGateway._parse_hypothesis_fields("no json") is None
    assert CrossProjectGateway._parse_hypothesis_fields(
        '{"source_pattern": "a"}'  # 缺字段
    ) is None


def test_gateway_register_and_discover():
    import tempfile, os
    # P2 (2026-08-06): tempfile 隔离 — 曾写生产 memory/
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        tmp = f.name
    try:
        store = PatternStore(tmp)
        gw = CrossProjectGateway(store, service=_NoLlmService())
        p = gw.register_pattern(
            name="Curiosity-Driven RL",
            domain="rl", problem_type="sparse_reward",
            solution_family="intrinsic_motivation",
            description="Intrinsic reward for novel states",
            mechanism="Curiosity bonus drives exploration of unknown states",
            source_project="DemoLab-VLA",
        )
        assert p.id.startswith("TP-")

        discovered = gw.discover(problem_description="sparse reward exploration",
                                 target_domain="rl", target_project="test")
        assert isinstance(discovered, list), "discover 应返回 list"

        if discovered:
            h = gw.generate_hypothesis(discovered[0], "target_proj", "rl", "exploration")
            assert h.source_pattern_id == discovered[0].id
            assert h.status == HypothesisStatus.PROPOSED
    finally:
        os.unlink(tmp)


def test_borrow_validate_loop():
    import tempfile, os
    # P2 (2026-08-06): tempfile 隔离 — 曾写生产 memory/
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        tmp = f.name
    try:
        store = PatternStore(tmp)
        gw = CrossProjectGateway(store, service=_NoLlmService())
        loop = BorrowValidateLoop(gw, store)

        gw.register_pattern(
            name="Domain Randomization", domain="ml",
            problem_type="distribution_shift", solution_family="aug",
            description="Add noise to training data",
            mechanism="Broader training distribution → better generalization",
            source_project="proj_a",
        )

        hypotheses = loop.borrow(
            problem_description="model fails on unseen data",
            target_project="test_project", target_domain="ml",
        )
        assert isinstance(hypotheses, list)

        loop.approve("TH-test")
        h = loop.get_hypothesis("TH-test")
        assert h is None or h.status in (HypothesisStatus.PROPOSED, HypothesisStatus.VALIDATING)
    finally:
        os.unlink(tmp)


def test_hypothesis_status_flow():
    h = TransferHypothesis(
        id="TH-flow", source_project="A", source_pattern_id="P1",
        target_project="B", target_domain="test",
        source_pattern="s", target_application="t",
        reason="r", expected_effect="e", risk="low",
    )
    assert h.status == HypothesisStatus.PROPOSED
    h.status = HypothesisStatus.VALIDATING
    assert h.status == HypothesisStatus.VALIDATING
    h.status = HypothesisStatus.CONFIRMED
    assert h.status == HypothesisStatus.CONFIRMED


def test_confidence_not_win_loss():
    """confidence由条件边界清晰度驱动,非胜负数( C修正)"""
    p = TransferablePattern(id="TP-conf", name="Conf Test", domain="ml",
                            problem_type="shift", solution_family="aug",
                            description="d", mechanism="m")
    initial = p.confidence
    # refuted 也提供有价值信息
    ev = TransferEvidence(hypothesis_id="TH-1", source_project="A", target_project="B",
                          outcome="refuted", why_failed="domain mismatch")
    p.add_evidence(ev)
    # evidence count增加了 → boundary 更清晰 → confidence 不降
    assert p.confidence >= initial, f"confidence 不应下降: {p.confidence} < {initial}"


if __name__ == "__main__":
    import traceback
    tests = [
        ("test_hypothesis_five_elements", test_hypothesis_five_elements),
        ("test_pattern_confidence", test_pattern_confidence),
        ("test_condition_matches", test_condition_matches),
        ("test_fingerprint_compute", test_fingerprint_compute),
        ("test_pattern_add_evidence", test_pattern_add_evidence),
        ("test_evidence_has_baseline", test_evidence_has_baseline),
        ("test_pattern_store_save_load", test_pattern_store_save_load),
        ("test_pattern_store_evidence_persists", test_pattern_store_evidence_persists),
        ("test_gateway_register_and_discover", test_gateway_register_and_discover),
        ("test_borrow_validate_loop", test_borrow_validate_loop),
        ("test_hypothesis_status_flow", test_hypothesis_status_flow),
        ("test_confidence_not_win_loss", test_confidence_not_win_loss),
    ]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✅ {name}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'🏆' if failed == 0 else '⚠️'}  Transfer: {passed}/{passed+failed} passed")
    sys.exit(failed)
