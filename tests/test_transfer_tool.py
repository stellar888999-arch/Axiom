"""TransferTool agent 工具测试 (33, 2026-08-13 补齐) — query / borrow。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.tools.base import TransferTool, ToolRegistry


@pytest.fixture
def transfer_components(tmp_path: Path):
    """临时 PatternStore + BorrowValidateLoop, monkeypatch get_transfer_components。

    注入 stub LLM (complete 抛异常 → gateway 模板回退) — 不调真实 DeepSeek API。
    """
    from src.server import api_server
    from src.transfer.borrow_validate import BorrowValidateLoop
    from src.transfer.gateway import CrossProjectGateway
    from src.transfer.pattern_store import PatternStore

    class _StubService:
        def available(self) -> bool:
            return False  # 不可用 → gateway 模板回退 (不调真实 LLM)

        def complete(self, *a, **k):  # noqa: ANN002
            raise RuntimeError("stub LLM (测试) — 不应被调用")

    store = PatternStore(store_path=str(tmp_path / "patterns.jsonl"))
    gateway = CrossProjectGateway(store=store, service=_StubService())
    loop = BorrowValidateLoop(gateway=gateway, store=store,
                              persist_path=str(tmp_path / "hyps.jsonl"))
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(api_server, "_transfer_store", store)
    monkeypatch.setattr(api_server, "_transfer_loop", loop)
    yield store, loop
    monkeypatch.undo()


def test_tool_registered():
    names = [s["name"] for s in ToolRegistry.get_schemas_sorted()]
    assert "transfer" in names


def test_query_empty(transfer_components):
    r = TransferTool().execute(action="query")
    assert r.success
    assert r.output["patterns"] == []


def test_query_finds_pattern(transfer_components):
    from src.transfer.models import TransferablePattern
    store, _ = transfer_components
    store.save(TransferablePattern(
        id="TP-X", name="LR decay", domain="machine_learning",
        problem_type="training_divergence", solution_family="optimizer",
        description="reduce LR on divergence", mechanism="warmup+decay",
        confidence=0.8, source_projects=["demolab"]))
    r = TransferTool().execute(action="query", query="divergence")
    assert r.success
    assert len(r.output["patterns"]) == 1
    assert r.output["patterns"][0]["name"] == "LR decay"


def test_query_by_domain(transfer_components):
    from src.transfer.models import TransferablePattern
    store, _ = transfer_components
    store.save(TransferablePattern(
        id="TP-Y", name="Aug", domain="robotics",
        problem_type="data_scarcity", solution_family="augmentation",
        description="augment data", mechanism="synthetic", confidence=0.5,
        source_projects=["demolab"]))
    r = TransferTool().execute(action="query", domain="robotics")
    assert r.success
    assert len(r.output["patterns"]) == 1


def test_borrow_matching(transfer_components):
    from src.transfer.models import TransferablePattern
    store, _ = transfer_components
    store.save(TransferablePattern(
        id="TP-Z", name="LR decay", domain="machine_learning",
        problem_type="training_divergence", solution_family="optimizer",
        description="reduce LR when loss diverges", mechanism="warmup+decay",
        confidence=0.8, source_projects=["demolab"]))
    r = TransferTool().execute(
        action="borrow", problem_description="loss diverges spikes",
        target_project="test_proj", max_candidates=1)
    assert r.success
    assert "hypotheses" in r.output


def test_bad_action(transfer_components):
    r = TransferTool().execute(action="nope")
    assert not r.success
