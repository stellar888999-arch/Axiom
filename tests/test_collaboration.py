# 多 Agent 协作编排层测试 — src/agent/collaboration.py (39 规范落地 MA1/MA2/MA4/MA7/MA9)
#
# 覆盖:
#   1. 小任务 → 自动放行 → 拓扑分批 → 派发第一批 (TASK_CREATED 带 cost_tier/accept)
#   2. 大任务 → 待人类确认 (pending_confirmations)
#   3. 人确认 decisions (rejected 剔除 + modified 改档) → 派发
#   4. 超时自动放行 (MA3 5min 默认放行)
#   5. 回收: TASK_PHASE_COMPLETE → 批次推进 (依赖屏障)
#   6. 全部完成 → REVIEW_REQUEST → REVIEW_RESULT → 归档 + COLLAB_FINISHED
#   7. 依赖断裂: 前置失败 → 依赖子任务跳过继续 (不阻塞)
#   8. 预算: 100% 停止派发
#   9. 权限: 委托子集校验拒绝

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.agent.collaboration import CollaborationOrchestrator
from src.agent.registry import AgentRegistry
from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event


# ═══════════════════════════════════════════════════════
# 夹具
# ═══════════════════════════════════════════════════════

def _plan(n_tasks=1, deps=None, budget=None):
    """构造规范 plan（39 ）。

    deps 提供时只应用于最后一个任务（显式依赖链场景，如 _plan(2, deps=["t1"]) → t2 依赖 t1）。
    """
    plan = []
    for i in range(n_tasks):
        if deps is not None:
            dep_list = list(deps) if i == n_tasks - 1 else []
        else:
            dep_list = [] if i == 0 else [f"t{i}"]
        plan.append({
            "task_id": f"t{i + 1}",
            "assignee_template": "coding",
            "desc": f"子任务 {i + 1}",
            "dep": dep_list,
            "accept": [f"验收 {i + 1}"],
            "cost_tier": budget[i] if budget else ("medium" if i == 0 else "high"),
            "estimated_cost": 1000 * (i + 1),
        })
    return plan


@pytest.fixture
def stack(tmp_path):
    bus = SQLiteEventBus(tmp_path / "bus.db")
    registry = AgentRegistry(db_path=tmp_path / "reg.db",
                             checkpoint_root=tmp_path / "ckpt")
    orch = CollaborationOrchestrator(
        bus, registry,
        planner=lambda goal, project="", budget=0: _plan(2),
        state_dir=tmp_path / "collab_state",
        archive_dir=tmp_path / "collab_archive",
        confirm_timeout_s=1,
        large_task_threshold=3,
    )
    return bus, registry, orch


def _all_events(bus, consumer="scheduler", caps=None):
    return bus.consume(consumer, capabilities=set(caps or []))


def _advance_planning(bus, orch):
    """42 P1-1/P1-2: start 后经 planner pipeline (orch.planner 为大脑) 出 PLAN_READY。"""
    from src.agent.planner import PlannerPipeline
    pipe = PlannerPipeline(bus, planner=orch.planner, consumer_id="test_planner")
    pipe.drain()
    orch.drain()


# ═══════════════════════════════════════════════════════
# 1. 小任务自动放行 + 派发
# ═══════════════════════════════════════════════════════

def test_small_task_auto_dispatch(stack):
    bus, registry, orch = stack
    cid = orch.start_collab("实现一个 demo", project="p1")
    _advance_planning(bus, orch)
    state = orch.get_collab(cid)
    assert state["stage"] == "executing"
    assert state["pending_confirmation"] is False
    # 第一批已派发 → TASK_CREATED 带 collab/cost_tier/accept
    tasks = [e for e in bus.peek("scheduler", capabilities=set())
             if e.type == "TASK_CREATED"]
    assert tasks, "应已派发 TASK_CREATED"
    t = tasks[0].payload
    assert t["collab_id"] == cid
    assert t["cost_tier"] in ("low", "medium", "high")
    assert t["accept"] == ["验收 1"]
    assert t["assignee_template"] == "coding"


# ═══════════════════════════════════════════════════════
# 2. 大任务 → 待人类确认
# ═══════════════════════════════════════════════════════

def test_large_task_awaits_confirmation(tmp_path):
    bus = SQLiteEventBus(tmp_path / "bus.db")
    registry = AgentRegistry(db_path=tmp_path / "reg.db")
    orch = CollaborationOrchestrator(
        bus, registry,
        planner=lambda goal, project="", budget=0: _plan(5),  # 5 子任务 → 大任务
        state_dir=tmp_path / "cs", archive_dir=tmp_path / "ca",
    )
    cid = orch.start_collab("大目标")
    _advance_planning(bus, orch)
    state = orch.get_collab(cid)
    assert state["stage"] == "awaiting_confirmation"
    assert state["pending_confirmation"] is True
    pending = orch.pending_confirmations()
    assert any(s["collab_id"] == cid for s in pending)


# ═══════════════════════════════════════════════════════
# 3. 人确认 decisions
# ═══════════════════════════════════════════════════════

def test_confirm_applies_decisions(stack):
    bus, registry, orch = stack
    # 大任务
    orch.planner = lambda goal, project="", budget=0: _plan(3)
    cid = orch.start_collab("大目标")
    _advance_planning(bus, orch)
    assert orch.get_collab(cid)["pending_confirmation"] is True
    orch.confirm(cid, decisions=[
        {"task_id": "t3", "decision": "rejected"},
        {"task_id": "t2", "decision": "modified", "cost_tier": "high"},
    ])
    state = orch.get_collab(cid)
    assert state["pending_confirmation"] is False
    assert state["stage"] == "executing"
    plan_ids = [t["task_id"] for t in state["plan"]]
    assert "t3" not in plan_ids  # rejected 剔除
    t2 = next(t for t in state["plan"] if t["task_id"] == "t2")
    assert t2["cost_tier"] == "high"  # modified 改档


# ═══════════════════════════════════════════════════════
# 4. 超时自动放行 (MA3)
# ═══════════════════════════════════════════════════════

def test_timeout_auto_approve(tmp_path):
    import time
    bus = SQLiteEventBus(tmp_path / "bus.db")
    registry = AgentRegistry(db_path=tmp_path / "reg.db")
    orch = CollaborationOrchestrator(
        bus, registry, planner=lambda g, p="", b=0: _plan(4),
        state_dir=tmp_path / "cs", archive_dir=tmp_path / "ca",
        confirm_timeout_s=0,  # 立即超时
    )
    cid = orch.start_collab("大目标")
    _advance_planning(bus, orch)
    assert orch.get_collab(cid)["pending_confirmation"] is True
    orch.drain()  # 触发超时自动放行
    state = orch.get_collab(cid)
    assert state["pending_confirmation"] is False
    assert state["stage"] == "executing"


# ═══════════════════════════════════════════════════════
# 5. 回收 → 批次推进（依赖屏障）
# ═══════════════════════════════════════════════════════

def test_collect_and_advance_batch(stack):
    bus, registry, orch = stack
    # plan: t1 无依赖, t2 依赖 t1 → 分批 [[t1], [t2]]
    orch.planner = lambda g, p="", b=0: _plan(2, deps=["t1"])
    cid = orch.start_collab("有依赖")
    _advance_planning(bus, orch)
    state = orch.get_collab(cid)
    assert state["batches"] == [["t1"], ["t2"]]
    # t1 完成 → 派发 t2
    bus.publish(make_event("TASK_PHASE_COMPLETE", "coding_1", {
        "task_id": "t1", "agent": "coding_1", "phase": "done",
        "summary": "完成", "success": True, "collab_id": cid,
        "artifacts": ["worktree/x.py"]}))
    assert orch.drain() == 1
    state = orch.get_collab(cid)
    assert "t1" in state["completed"]
    assert state["current_batch"] == 1
    tasks = [e for e in bus.peek("scheduler", capabilities=set())
             if e.type == "TASK_CREATED" and e.payload["task_id"] == "t2"]
    assert tasks, "t2 应在 t1 完成后被派发"


# ═══════════════════════════════════════════════════════
# 6. 全完成 → 评审 → 归档
# ═══════════════════════════════════════════════════════

def test_full_flow_review_archive(stack):
    bus, registry, orch = stack
    orch.planner = lambda g, p="", b=0: _plan(1)
    # S5 (2026-08-05): 汇总 LLM 走后台线程 — 打桩跳过真实 API (有 .env key 时 available()=True 会真调)
    orch._llm_summary = lambda state: ""
    cid = orch.start_collab("单任务")
    _advance_planning(bus, orch)
    bus.publish(make_event("TASK_PHASE_COMPLETE", "coding_1", {
        "task_id": "t1", "agent": "coding_1", "phase": "done",
        "summary": "完成", "success": True, "collab_id": cid}))
    assert orch.drain() == 1
    # S5 (2026-08-05): LLM 汇总移后台线程 — 汇总阶段异步, 轮询等 reviewing + review_request_id 双就绪
    #   (后台线程置 reviewing 后还要发 REVIEW_REQUEST 并写 review_request_id, 竞态须等全完成)
    state = orch.get_collab(cid)
    # P2 (2026-08-06): 曾 300 轮 (3s) — 全文件并发时后台线程调度慢, 偶发超时 flaky。
    #   同时容忍 get_collab 瞬时 None (后台线程写 state 延迟), 不直接 state["stage"]。
    for _ in range(600):
        if state is not None and state["stage"] == "reviewing" and state.get("review_request_id"):
            break
        time.sleep(0.01)
        state = orch.get_collab(cid)
    assert state["stage"] == "reviewing"
    # 回 REVIEW_RESULT（request_id 对账）
    req_id = state["review_request_id"]
    bus.publish(make_event("REVIEW_RESULT", "scheduler", {
        "request_id": req_id, "verdict": "pass",
        "votes": {"a": {"conclusion": "pass"}}, "minority": ""}))
    assert orch.drain() == 1
    state = orch.get_collab(cid)
    assert state["stage"] == "archived"
    assert state["archive_path"] and Path(state["archive_path"]).exists()
    archive = json.loads(Path(state["archive_path"]).read_text(encoding="utf-8"))
    assert archive["collab_id"] == cid
    assert archive["review"]["verdict"] == "pass"
    finished = [e for e in bus.peek("memory_manager", capabilities=set())
                if e.type == "COLLAB_FINISHED"]
    assert any(e.payload["collab_id"] == cid for e in finished)


# ═══════════════════════════════════════════════════════
# 7. 依赖断裂 → 跳过继续
# ═══════════════════════════════════════════════════════

def test_dependency_break_skips_dependents(stack):
    bus, registry, orch = stack
    orch.planner = lambda g, p="", b=0: _plan(2, deps=["t1"])
    cid = orch.start_collab("依赖断裂")
    _advance_planning(bus, orch)
    bus.publish(make_event("TASK_PHASE_COMPLETE", "coding_1", {
        "task_id": "t1", "agent": "coding_1", "phase": "done",
        "summary": "失败", "success": False, "collab_id": cid}))
    assert orch.drain() == 1
    state = orch.get_collab(cid)
    assert "t1" in state["failed"]
    assert "t2" in state["skipped"]  # 依赖 t1 的子任务跳过
    assert state["skipped"]["t2"]["reason"].startswith("前置")


def test_p529_skipped_batch_advances_not_stuck(stack):
    """P5-29 (2026-08-05, c_005 卡 executing 根因): 依赖断裂后批次推进, 不卡 executing。

    曾 _dispatch_batch 重派 skip 任务 + _on_task_complete 幂等 return False 不推进
    → 全被跳过的批永不 BATCH_COMPLETE → stage 永远 executing。
    """
    import time
    bus, registry, orch = stack
    orch.planner = lambda g, p="", b=0: _plan(2, deps=["t1"])
    orch._llm_summary = lambda state: ""  # 防真实 API (S5 后台汇总)
    cid = orch.start_collab("依赖断裂")
    _advance_planning(bus, orch)
    bus.publish(make_event("TASK_PHASE_COMPLETE", "coding_1", {
        "task_id": "t1", "agent": "coding_1", "phase": "done",
        "summary": "失败", "success": False, "collab_id": cid}))
    assert orch.drain() == 1
    state = orch.get_collab(cid)
    # P2 (2026-08-06): 容忍后台线程写 state 的瞬时 None (Windows 并发/文件写入延迟)
    #   曾直接 state["skipped"] → 偶发 TypeError: NoneType 不可下标 → flaky。
    for _ in range(100):
        if state is not None:
            break
        time.sleep(0.01)
        state = orch.get_collab(cid)
    assert "t2" in state["skipped"]
    # 批次应推进出 executing (t2 全被跳过 → 不派发 → 直接汇总/评审)
    # P2 (2026-08-06): 曾 200 轮 (2s) — 全文件并发时后台线程调度慢, 偶发超时 flaky。
    for _ in range(600):
        state = orch.get_collab(cid)
        if state["stage"] != "executing":
            break
        time.sleep(0.01)
    assert state["stage"] != "executing", "依赖断裂后批次应推进, 不卡 executing (P5-29)"
    # 迟到回执 t2 (模拟曾二次派发后完成) → 幂等不覆盖 skipped, 也不破坏状态
    bus.publish(make_event("TASK_PHASE_COMPLETE", "coding_1", {
        "task_id": "t2", "agent": "coding_1", "phase": "done",
        "summary": "迟到", "success": True, "collab_id": cid}))
    orch.drain()
    state = orch.get_collab(cid)
    assert "t2" in state["skipped"]
    assert state["stage"] != "executing"


# ═══════════════════════════════════════════════════════
# 8. 预算 100% 停止
# ═══════════════════════════════════════════════════════

def test_budget_stop(tmp_path):
    bus = SQLiteEventBus(tmp_path / "bus.db")
    registry = AgentRegistry(db_path=tmp_path / "reg.db")
    orch = CollaborationOrchestrator(
        bus, registry,
        planner=lambda g, p="", b=0: _plan(1),  # est 1000
        state_dir=tmp_path / "cs", archive_dir=tmp_path / "ca",
    )
    cid = orch.start_collab("超预算", budget_estimate=500)  # 估算 500 < 子任务 1000
    _advance_planning(bus, orch)
    state = orch.get_collab(cid)
    assert state["stage"] == "failed"  # 派发前预算已 100% 用尽 → 停止


# ═══════════════════════════════════════════════════════
# 9. 权限 — 委托子集校验
# ═══════════════════════════════════════════════════════

def test_permission_rejects_unknown_template(stack):
    bus, registry, orch = stack
    orch.planner = lambda g, p="", b=0: [
        {"task_id": "t1", "assignee_template": "not_a_template",
         "desc": "x", "dep": [], "accept": [], "cost_tier": "low",
         "estimated_cost": 0}]
    cid = orch.start_collab("非法模板")
    _advance_planning(bus, orch)
    state = orch.get_collab(cid)
    # 未注册模板 → 派发拒绝 → collab 失败
    assert state["stage"] == "failed"
    assert "not_a_template" in state["error"]


def test_events_registered(stack):
    from src.events.types import EVENT_REGISTRY, EventType
    for name in ("COLLAB_STARTED", "PLAN_READY", "TASK_CONFIRMED",
                 "BATCH_COMPLETE", "COLLAB_FINISHED"):
        assert name in EVENT_REGISTRY
        assert name in {t.value for t in EventType}
    # COLLAB_STARTED 应带 capability=planning (路由给 planner pipeline, 42 P1-2)
    assert EVENT_REGISTRY["COLLAB_STARTED"].get("capability") == "planning"
