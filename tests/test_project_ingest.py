"""FF6 项目转换 ingestion 测试 — research project add <path> 五步 (10_TODO Phase 2.8)"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.server.project_ingest import ProjectIngest


@pytest.fixture
def fake_project(tmp_path):
    """构造一个外部科研项目 (有 knowledge_base + CLAUDE.md)"""
    proj = tmp_path / "ext-proj"
    (proj / "knowledge_base").mkdir(parents=True)
    (proj / "CLAUDE.md").write_text("# Ext Proj — 外部项目\n\n> 测试项目\n", encoding="utf-8")
    (proj / "knowledge_base" / "00a_INDEX.md").write_text("# 索引\n", encoding="utf-8")
    (proj / "knowledge_base" / "01_ARCH.md").write_text("# 架构\n", encoding="utf-8")
    (proj / "knowledge_base" / "10_TODO.md").write_text("# 待办\n", encoding="utf-8")
    return proj


@pytest.fixture
def ingest(tmp_path):
    return ProjectIngest(tmp_path)


def test_add_five_steps(ingest, fake_project):
    """五步全走通: 校验→profile+L0→KB→registry→AGENTS.md"""
    result = ingest.add(fake_project)
    assert result["ok"] is True
    assert result["steps"]["1_validate"] == "ok"
    assert result["steps"]["2_profile_l0"] == "1 条 L0"
    assert result["steps"]["3_kb_import"] == "3 条"
    assert "4_registry_daemon" in result["steps"]
    assert result["steps"]["5_agents_md"] == "已存在"  # 有 CLAUDE.md 入口, 不生成

    proj = result["project"]
    assert proj["name"] == "Ext Proj"          # 从 CLAUDE.md 标题推断
    assert proj["kb_entries"] == 3
    assert proj["l0_entries"] == 1

    # profile 落盘
    profile_file = ingest.state_dir / f"{proj['name']}.json"
    assert profile_file.exists()
    profile = json.loads(profile_file.read_text(encoding="utf-8"))
    assert profile["status"] == "active"


def test_list_and_record(ingest, fake_project):
    ingest.add(fake_project)
    records = ingest.list()
    assert len(records) == 1
    assert records[0]["name"] == "Ext Proj"
    assert records[0]["path"] == str(fake_project)


def test_remove(ingest, fake_project):
    ingest.add(fake_project)
    assert ingest.remove("Ext Proj")["ok"] is True
    assert ingest.list() == []
    # 重复 remove → 报错
    assert ingest.remove("Ext Proj")["ok"] is False


def test_add_nonexistent_path(ingest):
    result = ingest.add("/nonexistent/path/xyz")
    assert result["ok"] is False
    assert "不存在" in result["error"]


def test_add_no_entry(ingest, tmp_path):
    """无入口文件的目录 → 拒绝 (Step 1 校验)"""
    empty = tmp_path / "no-entry"
    empty.mkdir()
    result = ingest.add(empty)
    assert result["ok"] is False
    assert "入口" in result["error"]


def test_l0_memory_written(ingest, fake_project):
    """Step 2: L0 Overview 记忆写入 Memory"""
    ingest.add(fake_project)
    from src.memory.memory_manager import MemoryManager

    memory = MemoryManager(base_path=ingest.agent_root / "memory")
    result = memory.query(tags=["ingested"])
    assert any("项目概览" in (e.title or "") for e in result.entries)
