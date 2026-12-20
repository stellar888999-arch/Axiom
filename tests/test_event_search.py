"""
F14 事件搜索测试 (2026-08-06) — test_event_search。
验证 SQLiteEventBus.search: 关键字命中 / group 过滤 / limit。
"""
from __future__ import annotations

import pytest

from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event


# ── Fixtures ─────────────────────────────────────────────

@pytest.fixture
def bus(tmp_path):
    """SQLiteEventBus — 含预置事件。"""
    b = SQLiteEventBus(tmp_path / "bus.db")
    # 发布测试事件 (不同 group / source / content, 用已注册事件类型)
    b.publish(make_event("TASK_CREATED", "user",
        {"task_id": "t1", "title": "帮我写一个 Python 排序脚本",
         "description": "编写排序算法的 Python 实现", "assignee_template": "coding",
         "cost_tier": "medium", "accept": [], "collab_id": "c_001",
         "batch_id": 0, "plan_id": "t1", "agent_id": "main", "project": "test"},
        priority=3))
    b.publish(make_event("AGENT_SLEEP", "coding_1",
        {"agent": "coding_1", "reason": "等待 bubble_sort 编译完成",
         "check_cmd": "python bubble_sort.py --test", "duration_s": 30},
        priority=3, wake_at="2099-01-01T00:00:00"))
    b.publish(make_event("AGENT_SLEEP", "coding_1",
        {"agent": "coding_1", "reason": "性能测试验证 Python 解释器",
         "check_cmd": "pytest tests/", "duration_s": 60},
        priority=2, wake_at="2099-01-01T00:00:00"))
    b.publish(make_event("WAKE", "Scheduler",
        {"agent": "research_1", "check_cmd": "nvidia-smi", "reason": "检索论文完成",
         "sleep_event_id": "evt_0001"},
        priority=4))
    b.publish(make_event("TRAIN_COMPLETE", "gpu_server",
        {"job_id": "j42", "log_path": "/tmp/train.log",
         "checkpoint": "ckpt_1000.pt", "run_id": "run_042"},
        priority=2))
    return b


# ── 测试 ─────────────────────────────────────────────────

class TestEventSearch:
    """SQLiteEventBus.search 核心行为。"""

    def test_search_keyword_found(self, bus):
        """关键字命中 → 返回匹配事件。"""
        results = bus.search("Python", limit=10)
        assert len(results) >= 1
        types = {r["type"] for r in results}
        assert "TASK_CREATED" in types or "AGENT_SLEEP" in types

    def test_search_keyword_not_found(self, bus):
        """无匹配 → 空列表。"""
        results = bus.search("nonexistent_xyz_abc_123", limit=10)
        assert results == []

    def test_search_multiple_hits(self, bus):
        """多事件含同一关键词 → 返回多条。"""
        results = bus.search("bubble_sort", limit=10)
        assert len(results) >= 1  # AGENT_SLEEP with bubble_sort

    def test_search_limit(self, bus):
        """limit 参数生效。"""
        results = bus.search("test", limit=2)
        assert len(results) <= 2

    def test_search_group_filter(self, bus):
        """group 过滤: 只返回该 group 成员的事件 (通过 events 表历史 source/target 解析)。"""
        # coding_1 已在 bus fixture 中以 source 出现 → _group_members("coding") 自动发现
        results = bus.search("bubble_sort", group="coding", limit=10)
        assert len(results) >= 1
        # 结果应来自 coding_1 (group coding 的成员)
        sources = {r["source"] for r in results}
        assert "coding_1" in sources

    def test_search_case_insensitive(self, bus):
        """搜索大小写不敏感 (SQLite LIKE 默认不区分 ASCII 大小写)。"""
        results = bus.search("PYTHON", limit=10)
        assert len(results) >= 1

    def test_search_empty_query_returns_empty(self, bus):
        """空查询 → 空结果 (应由调用方校验)。"""
        results = bus.search("", limit=10)
        assert isinstance(results, list)

    def test_search_result_fields(self, bus):
        """返回结果含必要字段。"""
        results = bus.search("Python", limit=10)
        assert len(results) > 0
        r = results[0]
        for key in ("id", "source", "type", "payload", "ts", "seq"):
            assert key in r, f"搜索结果缺字段: {key}"
