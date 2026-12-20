"""
多 Agent 分工协作编排层 (39) — CollaborationOrchestrator。

对应 39_MULTI_AGENT_COLLABORATION.md:


                → 派发(TASK_CREATED, cost_tier 锁模型 MA9) → 回收(TASK_PHASE_COMPLETE)
                → 依赖断裂(跳过/降级) → 汇总+评审(REVIEW_REQUEST→Memory L2) → 归档(collab_<id>.json)




集成: 作为 daemon 的一条 pipeline（consumer_id="main"）在事件循环里 drain —
  消费 TASK_CONFIRMED / TASK_PHASE_COMPLETE / BATCH_COMPLETE / REVIEW_RESULT / COLLAB_STARTED，
  同时公开 start_collab/confirm 供 api_server（前端 MA11）与测试调用。
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT
from .cost_router import CostRouter
from .permissions import PermissionMatrix
from .planner import build_planner
from ..events.sqlite_bus import IEventBus
from ..events.types import Event, make_event

# 协作事件（MA6 已登记 29/EVENT_REGISTRY）
COLLAB_EVENT_TYPES = frozenset({
    "COLLAB_STARTED", "PLAN_READY", "TASK_CONFIRMED", "BATCH_COMPLETE",
    "COLLAB_FINISHED", "TASK_PHASE_COMPLETE", "REVIEW_RESULT",
    "AGENT_FAILED",  # 2026-08-04 补断层: worker 失败也接协作 (依赖断裂)
    "TASK_ESCALATED",  # 42 R1: 超权限/同级需求回传 main → main 兜底 spawn/记录
    "GIT_COMMIT_DONE",  # 42 P5-2: 归档 GIT_COMMIT 回执 (不 ack → cursor 卡死)
})


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _now_ts() -> float:
    return datetime.now().timestamp()


def _extract_goal_from_plan(plan: list[dict]) -> str:
    """C3: 从 plan 的 task desc 中提取 goal（每 task 取首句）。"""
    descs = []
    for t in plan:
        d = t.get("desc", "") if isinstance(t, dict) else ""
        if d:
            # 取首句 (到第一个句号或 60 字)
            first = d.split("。")[0].split(".")[0][:60]
            descs.append(first)
    return "；".join(descs[:3]) if descs else "未命名协作"


class CollabState:
    """39  — 单个协作任务的可恢复状态（JSON 持久化到 state/collab_state/）。"""

    STAGES = ("started", "planning", "awaiting_confirmation", "executing",
              "summarizing", "reviewing", "archived", "failed")

    def __init__(self, collab_id: str, goal: str, project: str = "",
                 budget_estimate: int = 0, origin: str = "user"):
        self.collab_id = collab_id
        self.goal = goal
        self.project = project
        self.origin = origin
        self.stage: str = "started"
        self.plan: list[dict] = []
        self.batches: list[list[str]] = []
        self.current_batch: int = 0
        self.dispatched: dict[str, dict] = {}
        self.completed: dict[str, dict] = {}
        self.failed: dict[str, dict] = {}
        self.skipped: dict[str, dict] = {}
        self.pending_confirmation: bool = False
        self.confirm_deadline: float | None = None
        self.budget: dict[str, Any] = {
            "estimated": budget_estimate, "spent": 0, "warning_fired": False}
        self.review: dict[str, Any] = {}
        self.summary: str = ""
        self.archive_path: str = ""
        self.error: str = ""
        self.review_request_id: str = ""   # REVIEW_REQUEST 事件 id → REVIEW_RESULT 对账

        #   budget_explicit=True (显式给了上限): 计划总成本超 cap → 停 (派发前)
        #   budget_explicit=False (默认用 planner 估算): 花费跟踪, spent≥估算 → 停 (执行中)
        self.budget_capped: bool = True
        self.budget_explicit: bool = budget_estimate > 0
        self.escalations: list[dict] = []  # 42 R1: 超权限/同级需求回传记录
        self.git_commit: dict[str, Any] = {}  # 42 P5-2: 归档 GIT_COMMIT 请求/回执对账
        self.created_ts: str = _now()
        self.updated_ts: str = self.created_ts

    def setdefault_escalation(self, item: dict) -> None:
        self.escalations.append(item)

    # ── 序列化 ──
    _FIELDS = ("collab_id", "goal", "project", "origin", "stage", "plan",
               "batches", "current_batch", "dispatched", "completed", "failed",
               "skipped", "pending_confirmation", "confirm_deadline", "budget",
               "review", "summary", "archive_path", "error", "review_request_id",
               "budget_capped", "budget_explicit", "escalations", "git_commit",
               "created_ts", "updated_ts")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self._FIELDS}

    @classmethod
    def from_dict(cls, d: dict) -> "CollabState":
        s = cls(str(d.get("collab_id", "")), str(d.get("goal", "")),
                str(d.get("project", "")), int(d.get("budget_estimate") or 0),
                str(d.get("origin", "user")))
        for k in ("stage", "plan", "batches", "current_batch", "dispatched",
                  "completed", "failed", "skipped", "pending_confirmation",
                  "confirm_deadline", "budget", "review", "summary",
                  "archive_path", "error", "review_request_id", "budget_capped",
                  "budget_explicit", "escalations", "git_commit",
                  "created_ts", "updated_ts"):
            if k in d:
                setattr(s, k, d[k])
        return s


class CollaborationOrchestrator:
    """main 侧协作编排器 — 接收/分解/确认/分批/派发/回收/汇总/评审/归档。

    Args:
        bus: 事件总线
        registry: Agent Registry（spawn worker / 查询模板）
        planner: 分解函数 planner(goal, project, budget_estimate) -> plan（MA2，默认 LLM Pro）
        permissions: 权限矩阵（MA4/MA5 + MA10，默认 config/permissions.yaml）
        cost_router: 成本路由（MA9，cost_tier → 模型）
        state_dir: collab_state 落盘目录（中断恢复）
        archive_dir: collab_<id>.json 档案目录
        consumer_id: daemon pipeline 消费身份（默认 "main"）
        confirm_timeout_s: 人确认超时（默认 300s = 5min 放行）
        large_task_threshold: 判定"大任务需人确认"的子任务数下限
        budget_stop_ratio: 预算用尽停止比例（1.0 = 100% 停止）
        budget_warn_ratio: 预算预警比例（0.8 = 80% 预警）
    """

    def __init__(
        self,
        bus: IEventBus,
        registry,
        planner=None,
        permissions: PermissionMatrix | None = None,
        cost_router: CostRouter | None = None,
        state_dir: str | Path = "state/collab_state",
        archive_dir: str | Path = "state/collab_archive",
        consumer_id: str = "main",
        confirm_timeout_s: int = 300,
        large_task_threshold: int = 3,
        budget_stop_ratio: float = 1.0,
        budget_warn_ratio: float = 0.8,
    ):
        self.bus = bus
        self.registry = registry
        self.planner = planner or build_planner()
        self.permissions = permissions or PermissionMatrix()
        self.cost_router = cost_router or CostRouter()
        self.state_dir = Path(state_dir)
        self.archive_dir = Path(archive_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.consumer_id = consumer_id
        self.confirm_timeout_s = confirm_timeout_s
        self.large_task_threshold = large_task_threshold
        self.budget_stop_ratio = budget_stop_ratio
        self.budget_warn_ratio = budget_warn_ratio
        self._lock = threading.Lock()
        # P2 (2026-08-06): _save/_load 共用 RLock — collab-summary 后台线程与主线程并发。
        #   曾 _save_lock 只锁 _save: 后台线程 _load (read_text 持句柄) 时主线程 _save
        #   replace(target) → Windows 句柄冲突 WinError 5 → state 写失败 → get_collab None → flaky。
        #   RLock: 读改存序列跨 _load/_save 可重入, 且 handler 持 self._lock 再进本锁不嵌套死锁。
        self._save_lock = threading.RLock()
        # P2 (2026-08-06): 追踪后台线程 (collab-summary) — shutdown() join, 防测试结束
        #   线程仍写已清理的 state_dir (Windows PermissionError → pytest flaky)。
        self._threads: list[threading.Thread] = []

    # ══════════════════════════════════════════════════════
    # 公开 API（api_server 前端 MA11 / 测试）
    # ══════════════════════════════════════════════════════

    def start_collab(self, goal: str, project: str = "",
                     budget_estimate: int = 0, origin: str = "user") -> str:
        """阶段 0+1+2: 接收目标 → COLLAB_STARTED → planner 分解 → 人确认判断。

        42 P1-1/P1-2: planner 是真实管理层, 不在此同步函数化调用。
        main 发 COLLAB_STARTED(capability=planning) → planner pipeline 消费分解
        → 回 PLAN_READY → _on_plan_ready 进入人确认。
        """
        with self._lock:
            collab_id = self._next_collab_id()
            state = CollabState(collab_id, goal, project, budget_estimate, origin)
            state.stage = "planning"  # 等 planner 回 PLAN_READY
            self._save(state)

        # 阶段 0: 发 COLLAB_STARTED（capability=planning → 定向路由给 planner pipeline）
        # 42 P5-9 (2026-08-04): source 用 origin（人/发起者）而非 self.consumer_id —
        #   曾用 api-collab/orchestrator 实例 id 做 source, 事件审计身份错乱。
        #   source 语义 = "谁发起的", 与编排器实例无关。
        self.bus.publish(make_event(
            "COLLAB_STARTED", source=origin or "user", priority=4,
            payload={"collab_id": collab_id, "goal": goal, "project": project,
                     "budget_estimate": budget_estimate, "origin": origin}))
        return collab_id

    def _on_plan_ready(self, evt: Event) -> bool:
        """PLAN_READY (planner 分解完成) → 存 plan → 人确认判断 (39  阶段1→2)。"""
        payload = evt.payload
        collab_id = payload.get("collab_id")
        plan = payload.get("plan")
        if not collab_id or not isinstance(plan, list):
            return False
        with self._lock:
            state = self._load(collab_id)
            if state is None:

                # → planner 回 PLAN_READY 时 _load 返回 None → 任务被静默丢弃。
                # 修复: 从 PLAN_READY payload 初始化 CollabState (goal 从 plan 提取, project 取 payload)。
                goal = payload.get("goal") or _extract_goal_from_plan(plan)
                state = CollabState(
                    collab_id, goal,
                    project=payload.get("project", ""),
                    budget_estimate=payload.get("budget_estimate", 0),
                    origin=payload.get("origin", "agent"),
                )
                state.stage = "planning"
            if state.stage != "planning":
                return False  # 幂等
            state.plan = plan
            state.budget["estimated"] = state.budget.get("estimated", 0) or \
                self._estimate_budget(plan)
            self._save(state)
        self._maybe_await_confirmation(collab_id)
        return True

    def confirm(self, collab_id: str, decisions: list[dict] | None = None,
                plan: list[dict] | None = None, confirmed_by: str = "human") -> dict:
        """阶段 2 人确认: 应用 decisions（approved/modified/rejected）→ 拓扑分批 → 派发。


        daemon 再消费 TASK_CONFIRMED 事件时不应二次 dispatch → 防重复 TASK_CREATED）。
        """
        with self._lock:
            state = self._load(collab_id)
            if state is None:
                raise KeyError(f"collab 不存在: {collab_id}")
            already_dispatched = state.stage == "executing" and bool(state.dispatched)
            if plan:
                state.plan = plan
            if decisions:
                self._apply_decisions(state, decisions)
            state.pending_confirmation = False
            state.confirm_deadline = None
            self._save(state)

        if already_dispatched:
            return self.get_collab(collab_id)  # 幂等: 已派发, 不重复

        self.bus.publish(make_event(
            "TASK_CONFIRMED", source=confirmed_by or "human", priority=4,
            payload={"collab_id": collab_id, "plan": state.plan,
                     "decisions": decisions or []}))
        self._topological_batch_and_dispatch(collab_id)
        return self.get_collab(collab_id)

    def get_collab(self, collab_id: str) -> dict | None:
        state = self._load(collab_id)
        return state.to_dict() if state else None

    def list_collabs(self, project: str = "") -> list[dict]:
        """协作列表 —  项目隔离 (2026-08-10): project 非空 → 只返回该项目的协作。
        project="" → 全部 (兼容旧调用)。"""
        out = []
        for f in sorted(self.state_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if project and d.get("project", "") != project:
                    continue
                out.append(d)
            except (json.JSONDecodeError, OSError):
                continue
        return out

    def pending_confirmations(self) -> list[dict]:
        """待人类确认的协作任务清单（MA3 前端轮询）。"""
        return [s for s in self.list_collabs()
                if s.get("pending_confirmation") and s.get("stage") == "awaiting_confirmation"]

    def recover(self) -> int:
        """阶段 8 中断恢复: 扫描 executing 状态 collab，续派未完成的批次子任务 (39 )。"""
        resumed = 0
        for state in self._load_all():
            if state.stage != "executing":
                continue
            outstanding = [t for t in self._current_outstanding(state)]
            if outstanding:
                with self._lock:
                    self._save(state)
                self._dispatch_batch(state.collab_id, state.batches[state.current_batch]
                                     if state.batches else [])
                resumed += 1
        return resumed

    # ══════════════════════════════════════════════════════
    # daemon pipeline drain（事件驱动）
    # ══════════════════════════════════════════════════════

    def drain(self, limit: int = 20) -> int:
        """消费协作事件 + 超时自动放行（MA3 5min 无人确认默认放行）。返回处理数。


        协作事件。此前无过滤, target="main" 的 human_request 广播也路由到编排器 →
        不 ack → 游标卡死在该事件 → 其后协作事件全推不动 (daemon orchestrator 死循环)。
        现在类型不匹配的事件由 bus 直接跳过 (推进游标), 编排器不再吞人消息。
        """
        handled = self.timeout_auto_approve()
        events = self.bus.consume(self.consumer_id,
                                  capabilities={"coordinate", "collab"}, limit=limit,
                                  event_types=set(COLLAB_EVENT_TYPES))
        for evt in events:
            if evt.type not in COLLAB_EVENT_TYPES:
                # 防御: bus 过滤已挡, 兜底 ack 防任何漏网事件卡游标
                self.bus.ack(self.consumer_id, evt.id)
                continue
            try:
                meaningful = self._dispatch_event(evt)
                self.bus.ack(self.consumer_id, evt.id)  # 协作事件归本管线，一律 ack
                handled += 1 if meaningful else 0  # 登记类事件不计数
            except Exception:
                self.bus.ack(self.consumer_id, evt.id, failed=True)
        return handled

    def _dispatch_event(self, evt: Event) -> bool:
        """处理一个协作事件，返回是否做了有意义的工作（登记类事件只 ack 不计数）。"""
        if evt.type == "PLAN_READY":
            return self._on_plan_ready(evt)
        if evt.type == "TASK_ESCALATED":
            return self._on_escalated(evt)
        if evt.type == "TASK_CONFIRMED":
            return self._on_confirmed(evt)
        if evt.type == "TASK_PHASE_COMPLETE":
            return self._on_task_complete(evt)
        if evt.type == "AGENT_FAILED":
            return self._on_agent_failed(evt)
        if evt.type == "REVIEW_RESULT":
            return self._on_review_result(evt)
        if evt.type == "GIT_COMMIT_DONE":
            return self._on_git_commit_done(evt)
        if evt.type == "BATCH_COMPLETE":
            return self._on_batch_complete(evt)
        if evt.type == "COLLAB_STARTED":
            # 42 P1-2: COLLAB_STARTED(capability=planning) 由 PlannerPipeline 消费 —
            # 编排器不再同步分解, 此处不 ack (非本消费者可见范围)
            return False
        if evt.type == "COLLAB_FINISHED":
            return False
        return False

    def timeout_auto_approve(self) -> int:
        """MA3: 超过 confirm_deadline 的待确认 collab → 默认放行（不卡死流程）。"""
        approved = 0
        for state in self._load_all():
            if state.pending_confirmation and state.confirm_deadline \
                    and _now_ts() >= state.confirm_deadline:
                self.confirm(state.collab_id, confirmed_by="timeout")
                approved += 1
        return approved

    # ══════════════════════════════════════════════════════
    # 阶段实现
    # ══════════════════════════════════════════════════════

    def _maybe_await_confirmation(self, collab_id: str) -> None:
        """阶段 2: 大任务（跨多 worker / 高风险）→ 人确认；小任务 → 直接放行。"""
        with self._lock:
            state = self._load(collab_id)
            if self._needs_confirmation(state):
                state.stage = "awaiting_confirmation"
                state.pending_confirmation = True
                state.confirm_deadline = _now_ts() + self.confirm_timeout_s
                self._save(state)
            else:
                self._save(state)
        if not state.pending_confirmation:
            self._topological_batch_and_dispatch(collab_id)

    def _needs_confirmation(self, state: CollabState) -> bool:
        """大任务判定: 子任务 ≥ 阈值 或 跨多 worker 或 预算大（39  阶段2 大任务）。"""
        workers = {t.get("assignee_template") for t in state.plan}
        big_budget = state.budget.get("estimated", 0) >= 30000
        return (len(state.plan) >= self.large_task_threshold
                or len(workers) > 1 or big_budget)

    def _apply_decisions(self, state: CollabState, decisions: list[dict]) -> None:
        """人确认的逐项 decisions: approved(保留) / modified(改 desc/cost_tier) / rejected(剔除)。"""
        rejected_ids = {d.get("task_id") for d in decisions
                        if d.get("decision") == "rejected"}
        if rejected_ids:
            state.plan = [t for t in state.plan if t["task_id"] not in rejected_ids]
            # 剔除任务后清理依赖引用
            for t in state.plan:
                t["dep"] = [d for d in t.get("dep", []) if d not in rejected_ids]
        for d in decisions:
            if d.get("decision") == "modified":
                for t in state.plan:
                    if t["task_id"] == d.get("task_id"):
                        if d.get("desc"):
                            t["desc"] = d["desc"]
                        if d.get("cost_tier") in ("low", "medium", "high"):
                            t["cost_tier"] = d["cost_tier"]

    def _topological_batch_and_dispatch(self, collab_id: str) -> None:
        """阶段 3+4: 拓扑分批（Kahn）→ 派发第一批。"""
        with self._lock:
            state = self._load(collab_id)
            state.batches = self._topological_sort(state.plan)
            state.current_batch = 0
            state.stage = "executing"
            self._save(state)
        self._dispatch_batch(collab_id, state.batches[0] if state.batches else [])

    @staticmethod
    def _topological_sort(plan: list[dict]) -> list[list[str]]:
        """Kahn 拓扑分批: 无依赖的先并行，有依赖的等前置完成后派 (39  阶段3 批次屏障)。"""
        deps = {t["task_id"]: set(t.get("dep", [])) for t in plan}
        remaining = set(deps)
        batches: list[list[str]] = []
        while remaining:
            ready = [t for t in remaining if not (deps[t] & remaining)]
            if not ready:
                ready = [min(remaining)]  # 依赖环打破: 取环内最小 id 先派（保守）
            batches.append(ready)
            remaining -= set(ready)
        return batches

    def _dispatch_batch(self, collab_id: str, batch: list[str]) -> None:
        """阶段 4: 派发一批子任务 → TASK_CREATED（携带 cost_tier/accept → Scheduler spawn）。"""
        all_resolved = False
        with self._lock:
            state = self._load(collab_id)
            if state is None:
                return
            if self._budget_stopped(state):
                self._fail_collab(state, "预算已 100% 用尽，停止派发 (39 )")
                return
            for task_id in batch:
                task = next((t for t in state.plan if t["task_id"] == task_id), None)

                #   任务 (依赖断裂) 被当成新任务二次派发 → 完成回执被幂等丢弃 → batch 永不推进。
                if task is None or task_id in state.dispatched \
                        or task_id in state.skipped or task_id in state.failed:
                    continue
                # MA4/MA10: 模板必须存在（registry.spawn_worker 会 KeyError）+ main 委托子集校验
                if task["assignee_template"] not in self.registry.templates:
                    self._fail_collab(state,
                                      f"未知 worker 模板 {task['assignee_template']} (未注册)")
                    return
                if not self.permissions.can_spawn("main", task["assignee_template"]):
                    self._fail_collab(state, f"无权派发模板 {task['assignee_template']}")
                    return
                # 42 P3-2: 模型单点路由 — 只透传 cost_tier, 模型由 Scheduler/CostRouter 权威决定。
                # 不再在此预 route 存纸面 model (与 Scheduler 双重路由会不一致)。
                state.dispatched[task_id] = {
                    "task_id": task_id,
                    "assignee_template": task["assignee_template"],
                    "desc": task.get("desc", ""),
                    "cost_tier": task.get("cost_tier", "medium"),
                    "model": "",  # 由 Scheduler 路由 (executor 用 payload['model'])
                    "status": "queued",
                    # 42 P5-6: 记录计划成本 — 完成对账时用它抵扣 (曾无 cost 键, 抵扣 0 → 失真)
                    "estimated_cost": int(task.get("estimated_cost") or 0),
                    "ts": _now(),
                }
                state.budget["spent"] += int(task.get("estimated_cost") or 0)

                self.bus.publish(make_event(
                    "TASK_CREATED", source="main", priority=4,
                    payload={
                        "task_id": task_id,
                        "title": task.get("desc", "")[:60],
                        "description": task.get("desc", ""),
                        "assignee_template": task["assignee_template"],
                        "cost_tier": task.get("cost_tier", "medium"),
                        "accept": task.get("accept", []),
                        "collab_id": collab_id,
                        "batch_id": state.current_batch,
                        "plan_id": task_id,
                        "agent_id": "main",
                        "project": state.project,
                    }))
            self._warn_budget(state)

            all_resolved = all(
                t in state.completed or t in state.failed or t in state.skipped
                for t in batch
            )
            self._save(state)

        if all_resolved:
            self._advance_batch(collab_id)

    def _on_escalated(self, evt: Event) -> bool:
        """42 R1 (39 .3/.5): TASK_ESCALATED 超权限/同级需求回传 main。

        main 侧处理: ① 记录在案 (escalations) ② 模板合法且 main 可 spawn → main 兜底 spawn
        （需求被满足, 不静默丢弃 — 此前只发事件无消费者）。
        """
        payload = evt.payload
        template = payload.get("template", "")
        from_agent = payload.get("from_agent", "")
        with self._lock:
            collab_id = payload.get("collab_id", "")
            if collab_id:
                state = self._load(collab_id)
                if state is not None:
                    state.setdefault_escalation({
                        "ts": _now(), "from_agent": from_agent, "template": template,
                        "reason": payload.get("reason", ""), "title": payload.get("title", ""),
                        "task_id": payload.get("task_id", "")})
                    self._save(state)
        # main 兜底 spawn: 模板合法 + main 有权限 → 直接 spawn (需求被满足)
        if template in self.registry.templates \
                and self.permissions.can_spawn("main", template) \
                and from_agent:
            try:
                name = f"escalated-{template}"
                worker = self.registry.spawn_worker(template, name, manager_id="main")
                from .models import AgentStatus
                self.registry.transition(worker.id, AgentStatus.READY)
            except (KeyError, ValueError):
                pass
        return True

    def _on_confirmed(self, evt: Event) -> bool:
        """TASK_CONFIRMED — 事件驱动的确认（drain 通路）。"""
        payload = evt.payload
        collab_id = payload.get("collab_id")
        if not collab_id:
            return False
        self.confirm(collab_id, decisions=payload.get("decisions"),
                     plan=payload.get("plan"), confirmed_by=evt.source)
        return True

    def _on_agent_failed(self, evt: Event) -> bool:
        """AGENT_FAILED (24  B 上交) → 标记协作子任务失败 + 依赖断裂 (39  阶段6)。

        2026-08-04 补断层: 执行器失败时同时发 TASK_PHASE_COMPLETE(success=False) 和
        AGENT_FAILED — 编排器双保险消费；已标记则幂等跳过。
        """
        payload = evt.payload
        collab_id = payload.get("collab_id")
        task_id = payload.get("task_id")
        if not collab_id or not task_id:
            return False
        with self._lock:
            state = self._load(collab_id)
            if state is None:
                return False
            if task_id in state.failed or task_id in state.completed or task_id in state.skipped:
                return False  # 幂等 (TASK_PHASE_COMPLETE 已处理)
            state.failed[task_id] = {
                "task_id": task_id,
                "assignee": payload.get("agent", ""),
                "result_summary": payload.get("failure_summary", ""),
                "artifacts": [],
                "self_check": {},
                "failure": payload.get("reflection", ""),
                "ts": _now(),
            }
            if task_id in state.dispatched:
                state.dispatched[task_id]["status"] = "failed"
            # 依赖断裂: 依赖它的子任务跳过继续
            for t in state.plan:
                if task_id in t.get("dep", []) and t["task_id"] not in state.dispatched:
                    state.skipped[t["task_id"]] = {
                        "task_id": t["task_id"], "reason": f"前置 {task_id} 失败 (39  阶段6)",
                        "ts": _now()}
            self._save(state)
        self._advance_batch(collab_id)
        return True

    def _on_task_complete(self, evt: Event) -> bool:
        """阶段 5 回收: TASK_PHASE_COMPLETE → 记录结果 → 批次推进。"""
        payload = evt.payload
        collab_id = payload.get("collab_id")
        task_id = payload.get("task_id")
        if not collab_id or not task_id:
            return False
        already = False
        with self._lock:
            state = self._load(collab_id)
            if state is None:
                return False
            if task_id in state.completed or task_id in state.failed \
                    or task_id in state.skipped:

                #   二次派发的已 skip/failed 任务完成回执被吞 → batch 永不 BATCH_COMPLETE → 卡 executing。
                #   现在置 already 标记, 锁外仍 _advance_batch 推进批次。
                already = True
            else:
                success = payload.get("success", True) not in (False, "false", 0, "0")
                # 42 P5-6 (2026-08-04): 真实成本对账 — 派发时已把 estimated_cost 计入 spent,
                #   完成时若 executor 上报 actual_cost 则用真实值替换该任务计划估算; 否则保留
                #   计划累计（下限）。曾误用不存在的 dispatched['cost'] 键抵扣 0 + int(None) 被吞
                #   → spent 永远按计划估算累加, overspend 判定失真。
                est = 0
                try:
                    est = int(state.dispatched.get(task_id, {}).get("estimated_cost", 0) or 0)
                except (TypeError, ValueError):
                    est = 0
                actual_cost = payload.get("actual_cost")
                if actual_cost is not None:
                    try:
                        actual = float(actual_cost)
                        state.budget["spent"] = state.budget.get("spent", 0) - est + int(actual)
                        if task_id in state.dispatched:
                            state.dispatched[task_id]["actual_cost"] = actual
                            state.dispatched[task_id]["status"] = "completed"
                    except (TypeError, ValueError):
                        pass  # 非法实际成本 → 保留计划累计（不污染 spent）
                result = {
                    "task_id": task_id,
                    "assignee": payload.get("agent", ""),
                    "result_summary": payload.get("result_summary", payload.get("summary", "")),
                    "artifacts": payload.get("artifacts", []),
                    "self_check": payload.get("self_check", {}),
                    "accept_progress": payload.get("accept_progress"),
                    "actual_cost": actual_cost,
                    "ts": _now(),
                }
                if success:
                    state.completed[task_id] = result
                    if task_id in state.dispatched:
                        state.dispatched[task_id]["status"] = "completed"
                else:
                    state.failed[task_id] = result
                    if task_id in state.dispatched:
                        state.dispatched[task_id]["status"] = "failed"
                    # 阶段 6 依赖断裂: 依赖它的子任务跳过/降级继续（任务不阻塞）
                    for t in state.plan:
                        if task_id in t.get("dep", []) and t["task_id"] not in state.dispatched:
                            state.skipped[t["task_id"]] = {
                                "task_id": t["task_id"], "reason": f"前置 {task_id} 失败 (39  阶段6)",
                                "ts": _now()}
                self._save(state)

        self._advance_batch(collab_id)
        return not already

    def _advance_batch(self, collab_id: str) -> None:
        """批次屏障: 当前批次全部有结果 → BATCH_COMPLETE → 下一批 / 全部完成 → 汇总评审。


        会再次获取 self._lock 的方法（_summarize_and_review/_dispatch_batch）。
        """
        next_batch: list[str] = []
        with self._lock:
            state = self._load(collab_id)
            if state is None or state.stage != "executing":
                return
            if not state.batches:
                return
            batch = state.batches[state.current_batch]
            unresolved = [t for t in batch
                          if t not in state.completed and t not in state.failed
                          and t not in state.skipped]
            if unresolved:
                return
            completed_ids = [t for t in batch if t in state.completed]
            failed_ids = [t for t in batch if t in state.failed]
            self.bus.publish(make_event(
                "BATCH_COMPLETE", source="main", priority=3,
                payload={"collab_id": collab_id, "batch_id": state.current_batch,
                         "completed": completed_ids, "failed": failed_ids}))
            state.current_batch += 1
            if state.current_batch < len(state.batches):
                next_batch = state.batches[state.current_batch]
                state.stage = "executing"
            else:
                # 阶段 7 汇总 + 评审（锁外调用）
                state.stage = "summarizing"
            self._save(state)
        if next_batch:
            self._dispatch_batch(collab_id, next_batch)
        else:
            self._summarize_and_review(collab_id)

    def _on_batch_complete(self, evt: Event) -> bool:
        """BATCH_COMPLETE — 登记（批内状态已由回收推进，幂等，不计数）。"""
        return False

    def _on_git_commit_done(self, evt: Event) -> bool:
        """42 P5-2: GIT_COMMIT_DONE（target=main 的归档 commit 回执）→ 对账落档。

        此前无此分支 → drain 收到但 continue 不 ack → 编排器游标卡死在该事件
        （pending 永久堆积，其后任何协作事件都推不动）。现在: 按 orig_event_id
        匹配 collab 的 git_commit 记录 → 写入 status/hash → ack。
        """
        payload = evt.payload
        orig = payload.get("orig_event_id", "")
        status = payload.get("status", "")
        with self._lock:
            matched = False
            for s in self._load_all():
                if s.git_commit.get("request_event_id") == orig:
                    s.git_commit.update({
                        "status": status,
                        "commit_hash": payload.get("commit_hash", ""),
                        "missing_files": payload.get("missing_files", []),
                        "reason": payload.get("reason", ""),
                        "ts": _now(),
                    })
                    self._save(s)
                    matched = True
                    break
        return True  # 无匹配也 ack（消费职责已尽, 不阻塞游标）

    def _summarize_and_review(self, collab_id: str) -> None:
        """阶段 7: main 汇总整体结论草案 → REVIEW_REQUEST → 评审 → Memory L2 / 返工 Archive。
        S5 (2026-08-05): LLM 汇总移后台线程 — 曾同步 _llm_summary (Pro, 秒级) 持锁阻塞 daemon 主循环。
        后台线程不持锁计算, 完成后回状态机继续 REVIEW_REQUEST。"""
        with self._lock:
            state = self._load(collab_id)
            state.stage = "summarizing"
            self._save(state)
        t = threading.Thread(target=self._summarize_and_publish_review,
                             args=(collab_id,), name="collab-summary", daemon=True)
        t.start()
        self._threads.append(t)  # P2: 追踪以便 shutdown() join

    def shutdown(self, timeout: float = 5.0) -> None:
        """P2 (2026-08-06): join 后台线程 (collab-summary) — 测试/关闭时避免线程在
        state_dir 被清理后仍写文件 (Windows PermissionError → flaky)。幂等。"""
        threads, self._threads = list(self._threads), []
        for t in threads:
            try:
                t.join(timeout=timeout)
            except RuntimeError:
                pass  # 非 daemon 或未启动

    def _summarize_and_publish_review(self, collab_id: str) -> None:
        """后台线程: 快照状态 → 不持锁调 LLM Pro 汇总 (秒级) → 回锁置 reviewing + 发 REVIEW_REQUEST。"""
        with self._lock:
            state = self._load(collab_id)
        if state is None:
            return
        summary = self._build_summary(state)  # 不持锁 — LLM 秒级调用不阻塞 daemon 主循环
        with self._lock:
            state = self._load(collab_id)
            if state is None:
                return
            state.stage = "reviewing"
            state.summary = summary
            self._save(state)
        entry = {
            "id": f"collab_{collab_id}",
            "type": "experience",
            "content": f"协作任务 {collab_id}: {state.goal}\n结论: {state.summary}",
            "importance": 0.9,
            "tags": ["collab", state.project or "general"],
        }
        request = self.bus.publish(make_event(
            "REVIEW_REQUEST", source="main", priority=1,
            capability="review",
            payload={"entry": entry, "entry_type": "experience",
                     "context": state.summary, "kb_refs": [],
                     "round_limit": 3, "collab_id": collab_id,
                     # 42 P5-4: 排除本协作执行过任务的 worker — 评审独立性 (不评自己干的活)
                     "exclude_agents": sorted(self._collab_workers(state))}))
        with self._lock:
            state = self._load(collab_id)
            if state is None:
                return
            state.review_request_id = request.id  # REVIEW_RESULT 回执按此对账
            self._save(state)

    def _on_review_result(self, evt: Event) -> bool:
        """REVIEW_RESULT（target=main 的评审回执）: pass → Memory L2 + 归档；reject → Archive。"""
        payload = evt.payload
        collab_id = payload.get("collab_id") or (payload.get("entry") or {}).get("collab_id")
        request_id = payload.get("request_id", "")
        with self._lock:
            state = None
            if collab_id:
                state = self._load(collab_id)
            elif request_id:
                # REVIEW_RESULT 只回 request_id → 按 state.review_request_id 对账
                for s in self._load_all():
                    if s.review_request_id == request_id:
                        state = s
                        break
            if state is None:
                return False
            state.review = {"verdict": payload.get("verdict", "reject"),
                            "votes": payload.get("votes", {}),
                            "minority": payload.get("minority", "")}
            self._save(state)
        self._archive(state.collab_id, verdict=state.review.get("verdict", "reject"))
        return True

    @staticmethod
    def _collab_workers(state: CollabState) -> set[str]:
        """本协作执行过任务的 worker agent id 集 — 42 P5-4 评审独立性排除。"""
        workers: set[str] = set()
        for bucket in (state.completed, state.failed, state.skipped):
            for r in bucket.values():
                if r.get("assignee"):
                    workers.add(r["assignee"])
        return workers

    def _archive(self, collab_id: str, verdict: str = "pass") -> None:
        """阶段 8 归档: collab_<id>.json + COLLAB_FINISHED。"""
        with self._lock:
            state = self._load(collab_id)
            state.stage = "archived"

            executions = (
                [{**r, "task_id": t, "status": "completed"} for t, r in state.completed.items()]
                + [{**r, "task_id": t, "status": "failed"} for t, r in state.failed.items()]
                + [{**r, "task_id": t, "status": "skipped"} for t, r in state.skipped.items()]
            )
            archive = {
                "collab_id": collab_id, "goal": state.goal, "project": state.project,
                "plan": state.plan, "executions": executions,
                "batches": state.batches,
                "review": state.review,
                "final": state.summary,
                "ts": _now(),
            }
            path = self.archive_dir / f"collab_{collab_id}.json"
            # P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃损坏档案。
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(archive, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            tmp.replace(path)
            state.archive_path = str(path)
            self._save(state)
        self.bus.publish(make_event(
            "COLLAB_FINISHED", source="main", priority=3,
            payload={"collab_id": collab_id, "summary": state.summary,
                     "archive_path": str(path), "review_verdict": verdict}))

        # 提交 collab_<id>.json 档案 + 未跟踪的任务产物 (archiver 落盘文件)
        # 42 P5-1 (2026-08-04): 路径必须相对 repo 根 — 曾因 relative_to(Path.cwd()) 失配
        #   回退 basename → git status 找不到 → S13 完整性检查必拒。
        files = [self._repo_rel(path)]
        for f in sorted(self.archive_dir.glob("task_*.md")):
            files.append(self._repo_rel(f))
        git_req = self.bus.publish(make_event(
            "GIT_COMMIT_REQUEST", source="main", priority=3,
            capability="commit",
            payload={"commit_msg": f"collab {collab_id}: {str(state.goal)[:40]} 归档",
                     "files": files, "expected_files": files,
                     "reason": "协作完成归档 (42 P2-4 git 写锁)"}))
        # 42 P5-2 (2026-08-04): 记录请求事件 id → GIT_COMMIT_DONE(orig_event_id) 对账落档
        #   （此前编排器收 GIT_COMMIT_DONE 无分支 → 永不 ack → consumer cursor 卡死）
        with self._lock:
            state = self._load(collab_id)
            if state is not None:
                state.git_commit = {"request_event_id": git_req.id, "status": "pending"}
                self._save(state)

    @staticmethod
    def _repo_rel(p: Path) -> str:
        """相对 repo 根的 posix 路径 — resolve 双端再 relative_to (42 P5-1)。

        P3-10 (2026-08-06): 曾 relative_to(Path.cwd().resolve()) — 换 CWD 启动对不上根。
        """
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            try:
                return Path(p).as_posix()
            except Exception:
                return Path(p).name

    # ── 预算 (MA7) ────────────────────────────────────────

    def _budget_stopped(self, state: CollabState) -> bool:
        """MA7/42 P2-5: 预算 100% 停止 (39 )。

        默认启用 (budget_capped=True):
          - 显式上限 (budget_explicit): 计划总成本超 cap → 停 (派发前 won't fit)
          - 默认 (planner 估算): 已花费超估算 → 停 (执行中 overspend)
        """
        if not getattr(state, "budget_capped", True):
            return False
        est = state.budget.get("estimated", 0)
        if est <= 0:
            return False
        spent = state.budget.get("spent", 0)
        if getattr(state, "budget_explicit", False):
            total_plan = self._estimate_budget(state.plan)
            if total_plan > est * self.budget_stop_ratio:
                return True  # 计划成本超显式上限 → 停
        return spent >= est * self.budget_stop_ratio

    def _warn_budget(self, state: CollabState) -> None:
        est = state.budget.get("estimated", 0)
        spent = state.budget.get("spent", 0)
        if est > 0 and spent >= est * self.budget_warn_ratio and not state.budget.get("warning_fired"):
            state.budget["warning_fired"] = True  # 80% 预警（前端状态变色 / 弹窗, MA11）

    def _estimate_budget(self, plan: list[dict]) -> int:
        return sum(int(t.get("estimated_cost") or 0) for t in plan)

    def _fail_collab(self, state: CollabState, reason: str) -> None:
        state.stage = "failed"
        state.error = reason
        self._save(state)



    def _build_summary(self, state: CollabState) -> str:
        """生成整体结论草案 — 优先 LLM Pro (带 artifacts+Memory 摘要), 回退模板。"""
        try:
            llm = self._llm_summary(state)
            if llm and llm.strip():
                return llm
        except Exception:
            pass
        return self._template_summary(state)

    def _llm_summary(self, state: CollabState) -> str:
        """LLM Pro 综合 artifacts + 子任务结果 → 结构化整体结论。"""
        from ..deepseek.service import DeepSeekService
        from ..model_adapter.base import ModelMessage
        from ..model_adapter.responses import PRO_MODEL, pro_available
        if not pro_available():
            return ""
        svc = DeepSeekService(model=PRO_MODEL)
        # 组装子任务结果 + Memory 摘要给 LLM
        task_lines = []
        for tid, r in state.completed.items():
            task_lines.append(f"- {tid} (完成): {r.get('result_summary', '')[:300]}")
        for tid, r in state.failed.items():
            task_lines.append(f"- {tid} (失败): {r.get('result_summary', '')[:200]}")
        for tid, r in state.skipped.items():
            task_lines.append(f"- {tid} (跳过): {r.get('reason', '')[:100]}")
        prompt = (
            f"你是 main 主协调, 为协作任务 {state.collab_id} 生成整体结论草案 (39  阶段7)。\n"
            f"目标: {state.goal}\n项目: {state.project}\n"
            f"子任务结果:\n" + "\n".join(task_lines) +
            f"\n\n输出结构化结论: ①总体判断(成功/部分成功/失败) ②关键发现 ③风险/遗留 ④下一步建议。简洁, 中文。"
        )
        resp = svc.complete([ModelMessage(role="user", content=prompt)],
                            temperature=0.3, max_tokens=1000)
        return (resp.content or "").strip()

    def _template_summary(self, state: CollabState) -> str:
        done = len(state.completed)
        total = len(state.plan)
        failed = len(state.failed) + len(state.skipped)
        parts = [f"协作 {state.collab_id} 完成: 子任务 {done}/{total} 完成, "
                 f"{failed} 个失败/跳过 (依赖断裂), 预算 "
                 f"{state.budget['spent']}/{state.budget['estimated']}"]
        for task_id, r in state.completed.items():
            parts.append(f"- {task_id}: {r.get('result_summary', '')[:80]}")
        return "\n".join(parts)

    # ── 状态持久化 ────────────────────────────────────────

    def _next_collab_id(self) -> str:
        existing = [f.stem for f in self.state_dir.glob("*.json")]
        n = 1
        while f"c_{n:03d}" in existing:
            n += 1
        return f"c_{n:03d}"

    def _state_path(self, collab_id: str) -> Path:
        return self.state_dir / f"{collab_id}.json"

    def _save(self, state: CollabState) -> None:
        """M2: 原子写 — tmp→rename 防止双进程并发写时互相覆盖。

        P2 (2026-08-06): 加 _save_lock — 曾 collab-summary 后台线程与主线程并发
        _save 同一 state → Windows replace 冲突 (WinError 5) → 测试 flaky。
        """
        with self._save_lock:
            state.updated_ts = _now()
            target = self._state_path(state.collab_id)
            from src.concurrency.file_lock import FileLock
            with FileLock(target):
                tmp = target.with_suffix(".json.tmp")
                tmp.write_text(
                    json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(target)

    def _load(self, collab_id: str) -> CollabState | None:
        with self._save_lock:
            path = self._state_path(collab_id)
            if not path.exists():
                return None
            try:
                return CollabState.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                return None

    def _load_all(self) -> list[CollabState]:
        out = []
        for f in sorted(self.state_dir.glob("*.json")):
            try:
                out.append(CollabState.from_dict(
                    json.loads(f.read_text(encoding="utf-8"))))
            except (json.JSONDecodeError, OSError):
                continue
        return out

    def _current_outstanding(self, state: CollabState) -> list[str]:
        if not state.batches or state.current_batch >= len(state.batches):
            return []
        return [t for t in state.batches[state.current_batch]
                if t not in state.completed and t not in state.failed
                and t not in state.skipped and t not in state.dispatched]
