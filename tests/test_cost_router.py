"""成本感知调度 (21  Q3) 测试 — CostRouter 任务价值→模型 tier + rate limit 缓排"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.cost_router import CostRouter


def test_low_value_routes_flash():
    r = CostRouter().route({"task_value": "low", "assignee_template": "coding"})
    assert r.tier == "flash"
    assert r.model == "deepseek-flash"
    assert r.verify is False


def test_high_value_routes_pro():
    r = CostRouter().route({"task_value": "high", "assignee_template": "coding"})
    assert r.tier == "pro"
    assert r.model == "gpt-6.1-sol"
    assert r.verify is True


def test_critical_routes_reasoner():
    r = CostRouter().route({"task_value": "critical", "assignee_template": "coding"})
    assert r.tier == "reasoner"
    assert r.model == "deepseek-v4-reasoner"


def test_medium_has_verify():
    r = CostRouter().route({"task_value": "medium"})
    assert r.tier == "flash"      # medium 用 flash
    assert r.verify is True       # 但需要显式 verify 阶段


def test_unknown_value_uses_template_default():
    r = CostRouter().route({"assignee_template": "planner"})
    assert r.tier == "pro"        # planner 默认 pro
    r2 = CostRouter().route({"assignee_template": "research"})
    assert r2.tier == "flash"     # research 默认 flash


def test_failed_count_escalates_to_pro():

    r = CostRouter().route({"task_value": "low"}, failed_count=1)
    assert r.tier == "pro"
    # 失败 ≥2 → 强制 pro
    r2 = CostRouter().route({"task_value": "low"}, failed_count=2)
    assert r2.tier == "pro"


def test_invalid_template_falls_back_coding():
    r = CostRouter().route({"assignee_template": "nonexistent"})
    assert r.template == "coding"


def test_rate_limit_accumulates():
    router = CostRouter(rate_limit_window_s=60, rate_limit_threshold=3)
    assert router._rate_limit_reason() == ""       # 初始无 429
    for _ in range(3):
        router.record_rate_limit()
    reason = router._rate_limit_reason()
    assert "429" in reason                          # 超阈值 → 缓排判定
    r = router.route({})
    assert r.wait_reason != ""


def test_rate_limit_expires():
    import time
    router = CostRouter(rate_limit_window_s=1, rate_limit_threshold=2)
    router.record_rate_limit()
    router.record_rate_limit()
    assert router._rate_limit_reason() != ""       # 窗口内 → 判定
    time.sleep(1.1)                                 # 窗口过期
    assert router._rate_limit_reason() == ""        # 自动复位
