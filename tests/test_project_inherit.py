"""项目继承 (44, I-1/I-2, 2026-08-05)。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


@pytest.fixture
def ing(monkeypatch, tmp_path):
    from src.server.project_ingest import ProjectIngest
    i = ProjectIngest(tmp_path)
    yield i


def _write_project(root: Path, name: str) -> Path:
    p = root / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "CLAUDE.md").write_text(f"# {name}", encoding="utf-8")
    return p


def test_add_with_parent_and_chain(ing, tmp_path):
    parent_path = _write_project(tmp_path, "parent_proj")
    child_path = _write_project(tmp_path, "child_proj")
    # 先纳入父
    r1 = ing.add(parent_path, name="parent_proj")
    assert r1["ok"]
    # 子带 --parent
    r2 = ing.add(child_path, name="child_proj", parent="parent_proj")
    assert r2["ok"]
    rec = [p for p in ing.list() if p["name"] == "child_proj"][0]
    assert rec["parent"] == "parent_proj"
    # 继承链: 子 → 父
    chain = ing.resolve_chain("child_proj")
    assert chain["ok"]
    assert [c["name"] for c in chain["chain"]] == ["child_proj", "parent_proj"]


def test_add_parent_must_exist(ing, tmp_path):
    child_path = _write_project(tmp_path, "orphan")
    r = ing.add(child_path, name="orphan", parent="ghost_parent")
    assert not r["ok"]
    assert "未纳入" in r["error"]


def test_chain_cycle_detected(ing, tmp_path):
    a = _write_project(tmp_path, "a")
    b = _write_project(tmp_path, "b")
    ing.add(a, name="a")
    ing.add(b, name="b", parent="a")
    # 手工制造环: a → b (父循环)
    recs = ing._load_records()
    for rec in recs:
        if rec["name"] == "a":
            rec["parent"] = "b"
    ing.store_path.write_text(
        "\n".join(__import__("json").dumps(r, ensure_ascii=False) for r in recs),
        encoding="utf-8")
    chain = ing.resolve_chain("a")
    assert not chain["ok"]
    assert "环" in chain["error"]


# ── set_parent (2026-08-13, 前端继承设置) ───────────────


def test_set_parent_multi(ing, tmp_path):
    """P13 多父: set_parent 设多个父 → resolve_chain 展开全部祖先。"""
    for nm in ("root", "pa", "pb"):
        _write_project(tmp_path, nm)
        ing.add(tmp_path / nm, name=nm)
    child = _write_project(tmp_path, "child")
    ing.add(child, name="child", parent="root")
    r = ing.set_parent("child", ["pa", "pb", "root"])
    assert r["ok"]
    assert r["parents"] == ["pa", "pb", "root"]
    rec = [p for p in ing.list() if p["name"] == "child"][0]
    assert rec["parents"] == ["pa", "pb", "root"]
    assert rec["parent"] == "pa"  # 别名 = parents[0]
    chain = ing.resolve_chain("child")
    assert chain["ok"]
    names = [c["name"] for c in chain["chain"]]
    assert set(names) >= {"child", "pa", "pb", "root"}


def test_set_parent_cycle_rejected(ing, tmp_path):
    _write_project(tmp_path, "a")
    _write_project(tmp_path, "b")
    ing.add(tmp_path / "a", name="a")
    ing.add(tmp_path / "b", name="b", parent="a")
    r = ing.set_parent("a", ["b"])  # a→b→a 环
    assert not r["ok"]
    assert "环" in r["error"]
    # 记录未变 (拒绝后原父保留)
    rec = [p for p in ing.list() if p["name"] == "a"][0]
    assert rec.get("parent") != "b"


def test_set_parent_validation(ing, tmp_path):
    _write_project(tmp_path, "a")
    ing.add(tmp_path / "a", name="a")
    assert not ing.set_parent("ghost", ["a"])["ok"]         # 项目未纳入
    assert not ing.set_parent("a", ["ghost"])["ok"]         # 父未纳入
    assert not ing.set_parent("a", ["a"])["ok"]             # 不能继承自己


def test_set_parent_clear(ing, tmp_path):
    _write_project(tmp_path, "a")
    _write_project(tmp_path, "b")
    ing.add(tmp_path / "a", name="a")
    ing.add(tmp_path / "b", name="b", parent="a")
    r = ing.set_parent("b", [])
    assert r["ok"]
    rec = [p for p in ing.list() if p["name"] == "b"][0]
    assert rec["parents"] == []
    assert rec["parent"] == ""
