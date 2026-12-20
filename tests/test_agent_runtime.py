
#
# 覆盖:
#   A. 评审小组单元: 默认 reasoner 佐证 pass/reject + 脚本 reasoner 多数决动力学
#   B. 写锁→评审全链路: 高价值经验挂起 → runtime 跑评审 → pass 入库 L1 / reject 降级 Archive
#   C. Scheduler: sleep_agent → AGENT_SLEEP 定时门 → WAKE + 状态恢复
#   D. Scheduler: TASK_CREATED → spawn worker
#   E. Scheduler 不偷 capability 事件 (TRAIN_COMPLETE 留给 experiment_agent)
#   F. 恢复协议: build_resume_context (checkpoint 摘要 + WAKE 信封)

import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.agent import AgentRegistry, AgentRuntime, AgentStatus, ReviewPanel
from src.agent.models import checkpoint_entries
from src.agent.review import default_reasoner, load_kb_from_path
from src.events.memory_write_lock import MemoryWritePipeline
from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event
from src.memory.memory_manager import MemoryLevel, MemoryManager


@pytest.fixture
def stack(tmp_path):
    """事件总线 + 写锁 + Registry + 评审小组 + Runtime 全栈（共享同一 bus/registry）。"""
    bus = SQLiteEventBus(tmp_path / "bus.db")
    manager = MemoryManager(base_path=str(tmp_path / "memory"))
    pipe = MemoryWritePipeline(manager, bus, review_threshold=0.9,
                               pending_root=tmp_path / "pending")
    registry = AgentRegistry(db_path=tmp_path / "reg.db",
                             checkpoint_root=tmp_path / "ckpt")
    panel = ReviewPanel(registry, bus,
                        kb_loader=lambda req: load_kb_from_path(manager.base_path))
    runtime = AgentRuntime(bus, registry, panel)
    return bus, manager, pipe, registry, panel, runtime


# ═══════════════════════════════════════════════════════
# A. 评审小组单元
# ═══════════════════════════════════════════════════════

def _publish_review_request(bus, entry=None):
    return bus.publish(make_event(
        "REVIEW_REQUEST", source="memory_manager", priority=1, capability="review",
        payload={"entry": entry or {"content": "x", "proposed_type": "experience"},
                 "entry_type": "experience", "context": "", "kb_refs": [], "round_limit": 3},
    ))


def _wait_for_review_result(bus, pipe, timeout_s=4.0):
    """42  P2: 评审异步后台线程 — 轮询直到 REVIEW_RESULT 被写锁消费 (入库/Archive)。"""
    import time
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if pipe.drain() > 0:
            return
        time.sleep(0.05)
    raise AssertionError("异步评审超时 — REVIEW_RESULT 未在限定时间内被消费")


def test_default_reasoner_pass_with_corroborating_kb():
    entry = {"content": "原因：cv2.VideoCapture 缓存导致崩溃；方案：open→seek→read→close 逐帧读取"}
    kb = [{"id": "kb1", "content": "经验：cv2.VideoCapture 用 open seek read close 逐帧读取避免崩溃"}]
    out = default_reasoner("research_1", entry, kb, round_no=1)
    assert out["conclusion"] == "pass"
    assert out["citation"] == "kb1"


def test_default_reasoner_reject_without_kb():
    entry = {"content": "原因：A；方案：B"}
    out = default_reasoner("research_1", entry, [], round_no=1)
    assert out["conclusion"] == "reject"
    assert out["citation"] == ""


def test_panel_majority_pass_with_scripted_reasoner(stack):
    bus, _, _, _, panel, _ = stack

    def _order_based_reasoner(conclusions):

        #   无法按 "reviewer_3" 预判 → 按评审员**首次调用序**分票 (reviewers 顺序稳定)
        seen = []

        def reasoner(agent_id, entry, kb, round_no, others=None):
            if agent_id not in seen:
                seen.append(agent_id)
            idx = seen.index(agent_id)
            c = conclusions[min(idx, len(conclusions) - 1)]
            return {"conclusion": c,
                    "citation": "kb1" if c == "pass" else "", "note": ""}
        return reasoner

    # 第 3 个评审员 reject → 2:1 pass (42 P2-11 纯只读模板)
    panel.reasoner = _order_based_reasoner(["pass", "pass", "reject"])
    req = _publish_review_request(bus)
    assert panel.drain() == 1
    # REVIEW_RESULT 定向回 memory_manager
    results = bus.consume("memory_manager", capabilities={"memory"})
    result = next(e for e in results if e.type == "REVIEW_RESULT")
    assert result.payload["verdict"] == "pass"
    assert result.payload["request_id"] == req.id
    votes = result.payload["votes"]
    reject_ids = [aid for aid, v in votes.items() if v["conclusion"] == "reject"]
    assert len(reject_ids) == 1, f"应有且仅有 1 张 reject 票: {votes}"
    assert reject_ids[0] in result.payload["minority"]
    # 评审 agent 用完即杀
    assert all(a.status == AgentStatus.TERMINATED
               for a in panel.registry.list_agents()
               if a.pool.value == "temporary")


def test_panel_p524_kb_irrelevant_uses_plain_majority(stack):
    """P5-24 (2026-08-05): KB 域与主题无关 → 全票无引用 → 不再永远 reject, 退化为普通多数决。
    2 pass + 1 reject (全部无引用) → pass; 曾全部无引用被丢弃 → n_pass=n_reject=0 → 永远 reject。"""
    bus, _, _, _, panel, _ = stack

    def reasoner(agent_id, entry, kb, round_no, others=None):
        # KB 无关 → 全部无引用, 但评审员基于条目质量给出真实结论 (2:1 pass)
        # (53 重构: 临时评审员 id 随机 → 按首次调用序, 第 3 个 reject)
        if not hasattr(reasoner, "_seen"):
            reasoner._seen = []
        if agent_id not in reasoner._seen:
            reasoner._seen.append(agent_id)
        idx = reasoner._seen.index(agent_id)
        return {"conclusion": "reject" if idx == 2 else "pass",
                "citation": "", "note": "无相关 KB"}

    panel.reasoner = reasoner
    req = _publish_review_request(bus)
    assert panel.drain() == 1
    result = bus.consume("memory_manager", capabilities={"memory"})
    result = next(e for e in result if e.type == "REVIEW_RESULT")
    assert result.payload["verdict"] == "pass"
    assert not result.payload.get("undecided")
    # 全票 reject 无引用 → reject (P5-24: 无引用不再被丢弃为永远 reject, 普通多数决生效)
    panel.reasoner = lambda agent_id, entry, kb, round_no, others=None: {
        "conclusion": "reject", "citation": "", "note": "无相关 KB"}
    req2 = _publish_review_request(bus)
    assert panel.drain() == 1
    results2 = bus.consume("memory_manager", capabilities={"memory"})
    result2 = next(e for e in results2
                   if e.type == "REVIEW_RESULT" and e.payload["request_id"] == req2.id)
    assert result2.payload["verdict"] == "reject"


def test_step_survives_event_exception(stack):
    """P5-27 (2026-08-05): 单条坏事件处理抛异常 → step() 不炸 daemon, ack-failed 继续。

    曾 step() 逐事件无 try/except → 任一事件异常 → daemon _tick/run 崩溃 (c_005 协作执行阶段宕机)。
    """
    bus, _, _, _, _, runtime = stack

    def broken_route(payload, *, failed_count=0):
        raise RuntimeError("cost_router 模拟异常")

    runtime.cost_router.route = broken_route
    bus.publish(make_event("TASK_CREATED", "main", {
        "task_id": "t1", "title": "测试", "assignee_template": "coding"}))
    handled = runtime.step()  # 不应抛异常
    assert handled == 0  # 事件 ack-failed, 不计 handled


def test_panel_undecided_defers_to_main(stack):
    bus, _, _, _, panel, _ = stack

    def reasoner(agent_id, entry, kb, round_no, others=None):
        # pass / reject / abstain → 1:1:1 → undecided → 保守 reject + defer (42 P2-11 reviewer 模板)
        # (53 重构: 临时评审员 id 随机 → 按首次调用序分票)
        if not hasattr(reasoner, "_seen"):
            reasoner._seen = []
        if agent_id not in reasoner._seen:
            reasoner._seen.append(agent_id)
        idx = reasoner._seen.index(agent_id)
        c = ("pass", "reject", "abstain")[min(idx, 2)]
        return {"conclusion": c, "citation": "", "note": ""}

    panel.reasoner = reasoner
    _publish_review_request(bus)
    assert panel.drain() == 1
    result = bus.consume("memory_manager", capabilities={"memory"})
    result = next(e for e in result if e.type == "REVIEW_RESULT")
    assert result.payload["verdict"] == "reject"
    assert result.payload.get("undecided") is True
    assert result.payload.get("defer_to_main") is True


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

HIGH_VALUE_CONTENT = (
    "原因：cv2.VideoCapture 缓存累积导致 ffmpeg 内存崩溃，V10e 连续 5 次中断训练；"
    "方案：把读取方式改为 open→seek→read→close 逐帧读取，用完立刻释放句柄；"
    "修复后 V10e 恢复训练不再崩溃（解决思路已确认）。"
)


def _seed_kb(manager, content):
    """预置一条共享 KB 经验（评审佐证用）。"""
    from src.memory.memory_manager import MemoryEntry, MemoryType
    manager.save(MemoryEntry(
        id="kb_cv2", type=MemoryType.EXPERIENCE, level=MemoryLevel.CORE,
        title="cv2 缓存经验", content=content, importance=0.8,
        tags=["cv2", "v10"]))


def _high_value_write(bus):

    return bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {
        "summary": HIGH_VALUE_CONTENT * 2,
        "trigger": "manual",
    }))


def test_full_review_flow_pass_saves_l1(stack):
    bus, manager, pipe, _, _, runtime = stack
    _seed_kb(manager, "经验：cv2.VideoCapture 用 open seek read close 逐帧读取避免缓存崩溃（V10e）")
    _high_value_write(bus)

    # 1. 写锁: 高价值 → 挂起，不入库
    assert pipe.drain() == 1
    assert manager.query(keywords=["ffmpeg"], limit=5).total == 0  # 未入库
    assert len(list(pipe.pending_root.glob("*.json"))) == 1         # pending 持久化


    assert runtime.step() == 1
    # 3. 写锁: 消费 REVIEW_RESULT → pass → 入库 L1 (轮询等待异步评审完成)
    _wait_for_review_result(bus, pipe)

    entries = manager.query(keywords=["ffmpeg"], limit=5).entries
    assert len(entries) == 1
    assert entries[0].level == MemoryLevel.CORE           # 通过 → L1
    assert entries[0].confidence == 0.7                   # 过评审 → 高置信
    assert entries[0].metadata["review"]["verdict"] == "pass"
    assert len(list(pipe.pending_root.glob("*.json"))) == 0  # pending 已清理


def test_full_review_flow_reject_goes_archive(stack):
    bus, manager, pipe, _, _, runtime = stack
    # 不预置佐证 KB → 评审 reject
    _high_value_write(bus)
    assert pipe.drain() == 1
    assert runtime.step() == 1
    _wait_for_review_result(bus, pipe)  # 42 P2: 异步评审等待

    entries = manager.query(keywords=["ffmpeg"], limit=5).entries
    assert len(entries) == 1
    assert entries[0].level == MemoryLevel.ARCHIVE       # 不通过 → 降级 Archive
    assert entries[0].confidence == 0.3
    assert entries[0].metadata["review"]["verdict"] == "reject"


# ═══════════════════════════════════════════════════════
# C. Scheduler: sleep/wake 定时 (25)
# ═══════════════════════════════════════════════════════

def test_sleep_wake_cycle(stack):
    bus, _, _, registry, _, runtime = stack
    exp = registry.spawn_worker("experiment", "exp_1")
    registry.transition(exp.id, AgentStatus.READY)
    registry.transition(exp.id, AgentStatus.RUNNING)

    # 休眠: running → waiting + AGENT_SLEEP (wake_at 未来)
    sleep_evt = runtime.sleep_agent(exp.id, duration_s=3600, reason="等训练",
                                    check_cmd="tail -1 train.log")
    assert registry.get(exp.id).status == AgentStatus.WAITING
    assert registry.get(exp.id).timer_event_id == sleep_evt.id

    # 未到点: scheduler 看不见 AGENT_SLEEP → 不产生 WAKE
    assert runtime.step() == 0
    wakes = bus.consume(exp.id, capabilities=set())
    assert all(e.type != "WAKE" for e in wakes)

    # 模拟到点: 把 AGENT_SLEEP 的 wake_at 改成过去
    past = (datetime.now() - timedelta(minutes=1)).isoformat(timespec="seconds")
    with bus._connect() as conn:
        conn.execute("UPDATE events SET wake_at = ? WHERE id = ?", (past, sleep_evt.seq))
        conn.commit()

    # scheduler 消费 AGENT_SLEEP → 发 WAKE + agent 恢复 ready
    assert runtime.step() == 1
    assert registry.get(exp.id).status == AgentStatus.READY
    wakes = bus.consume(exp.id, capabilities=set())
    wake = next(e for e in wakes if e.type == "WAKE")
    assert wake.payload["check_cmd"] == "tail -1 train.log"
    assert wake.payload["sleep_event_id"] == sleep_evt.id


# ═══════════════════════════════════════════════════════
# D. Scheduler: TASK_CREATED → spawn worker
# ═══════════════════════════════════════════════════════

def test_task_created_spawns_worker(stack):
    bus, _, _, registry, _, runtime = stack
    bus.publish(make_event("TASK_CREATED", "user", {
        "task_id": "t42", "title": "修复 V10e 训练", "description": "部署补丁"}))
    assert runtime.step() == 1
    workers = [a for a in registry.list_agents() if a.role == "coding_agent"]
    assert len(workers) == 1
    assert workers[0].status == AgentStatus.READY
    assert workers[0].name == "task-t42"
    assert bus.stats()["by_status"]["done"] >= 1  # TASK_CREATED 已 ack


def test_task_created_layered_assignee_and_manager(stack):
    """分层 agent 通电: TASK_CREATED 带 assignee_template/agent_id → spawn 对应模板 + 挂到发起 agent 名下。"""
    bus, _, _, registry, _, runtime = stack
    bus.publish(make_event("TASK_CREATED", "main_1", {
        "task_id": "r7", "title": "调研", "assignee_template": "research",
        "agent_id": "main_1", "worker_type": "research"}))
    assert runtime.step() == 1
    workers = [a for a in registry.list_agents() if a.template_id == "research"]
    assert len(workers) == 1
    assert workers[0].name == "task-r7"


def test_delegate_reuses_existing_worker(stack):
    """agent 驱动路径 (39  + spawn_worker/delegate_task 工具):
    delegate 到已 spawn 的 worker → 复用不新建 (修 X 空转 bug)。"""
    bus, _, _, registry, _, runtime = stack
    # spawn_worker 工具创建的 worker X (READY)
    x = registry.spawn_worker("coding", "我的代码手", manager_id="main")
    registry.transition(x.id, AgentStatus.READY)
    n_before = len(registry.list_agents())
    # delegate_task X → TASK_CREATED agent_id=X → 应复用 X
    bus.publish(make_event("TASK_CREATED", "main", {
        "task_id": "d1", "title": "写一个函数", "agent_id": x.id,
        "assignee_template": "coding"}))
    runtime.step()
    # 没有新建 worker (总数不变), X 被复用
    assert len(registry.list_agents()) == n_before
    x2 = registry.get(x.id)
    assert x2 is not None
    assert x2.status in (AgentStatus.READY, AgentStatus.RUNNING)


# ═══════════════════════════════════════════════════════
# E. Scheduler 不偷 capability 事件
# ═══════════════════════════════════════════════════════

def test_scheduler_does_not_steal_capability_events(stack):
    bus, _, _, _, _, runtime = stack
    bus.publish(make_event("TRAIN_COMPLETE", "watcher", {
        "job_id": "j1", "log_path": "log", "checkpoint": "ckpt", "run_id": "r1"},
        capability="evaluation"))
    # scheduler 无 evaluation 能力 → 不消费
    assert runtime.step() == 0
    assert bus.stats()["by_status"]["pending"] == 1
    # experiment_agent 消费者能拿到
    events = bus.consume("experiment_agent", capabilities={"evaluation"})
    assert [e.type for e in events] == ["TRAIN_COMPLETE"]


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_resume_context_builds_protocol(stack):
    bus, _, _, registry, _, runtime = stack
    coder = registry.spawn_worker("coding", "代码手")
    registry.transition(coder.id, AgentStatus.READY)
    registry.transition(coder.id, AgentStatus.RUNNING)
    # 落 checkpoint
    registry.transition(coder.id, AgentStatus.PAUSED, checkpoint=checkpoint_entries(
        registry.get(coder.id), {"phase": "plan"}, ["续跑 V10e"], ["video_cache"], ["v10"]))
    # 挂起 WAKE（模拟 sleep 后被唤醒的待投递事件）
    bus.publish(make_event("WAKE", "scheduler", target=coder.id, priority=4,
                           payload={"agent": coder.id, "check_cmd": "check",
                                    "reason": "到点", "sleep_event_id": "e9"}))

    ctx = runtime.build_resume_context(coder.id)
    assert ctx["system_prompt_ref"] == "templates/coding.md"
    assert ctx["memory_load"]["level0"] is True
    assert ctx["memory_load"]["level1_keys"] == ["v10"]
    assert ctx["checkpoint_summary"]["todo"] == ["续跑 V10e"]
    assert any(w["type"] == "WAKE" for w in ctx["wake_events"])


def test_peek_does_not_advance_cursor(stack):
    bus, _, _, _, _, _ = stack
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {"summary": "x"}))
    assert bus.get_cursor("probe") == 0
    seen = bus.peek("probe", capabilities={"memory"})
    assert len(seen) == 1
    assert bus.get_cursor("probe") == 0  # peek 不推进游标
    # 之后 consume 仍能拿到
    assert len(bus.consume("probe", capabilities={"memory"})) == 1
