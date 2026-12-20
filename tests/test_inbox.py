"""manager 收件箱 (39 c, CM-2/CM-3, 2026-08-05)。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


@pytest.fixture
def inbox(monkeypatch, tmp_path):
    from src.agent import inbox as m
    monkeypatch.setattr(m, "REPORTS_DIR", tmp_path / "reports")
    yield m


def test_append_and_read(inbox):
    inbox.append_report("research_1", {"kind": "report", "from": "sub_research_1", "summary": "查到了"})
    inbox.append_report("research_1", {"kind": "escalate", "from": "sub_research_1", "requirement": "要协助"})
    entries = inbox.read_inbox("research_1")
    assert len(entries) == 2
    assert entries[0]["from"] == "sub_research_1"
    assert entries[1]["kind"] == "escalate"


def test_manager_isolated(inbox):
    inbox.append_report("research_1", {"from": "r1", "summary": "a"})
    inbox.append_report("main_1", {"from": "m1", "summary": "b"})
    assert len(inbox.read_inbox("research_1")) == 1
    assert len(inbox.read_inbox("main_1")) == 1
    assert inbox.read_inbox("ghost") == []


def test_append_ignores_empty_manager(inbox):
    inbox.append_report("", {"from": "x"})  # 不应抛错
    assert inbox.read_inbox("") == []
