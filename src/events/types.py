"""
事件类型注册表 v0.4 — 事件信封 + 20 个事件类型的字段级定义。

来源: knowledge_base/29_EVENT_REGISTRY.md (唯一权威定义)
规则: 新增事件类型必须先登记于 29，再在这里定义 dataclass + schema 校验。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class EventType(Enum):
    """20 个注册事件类型 (29 , 39  协作类 4 个 + 46  POISON_EVENT_DETECTED)。"""

    TASK_CREATED = "TASK_CREATED"
    TASK_PHASE_COMPLETE = "TASK_PHASE_COMPLETE"
    AGENT_FAILED = "AGENT_FAILED"
    TASK_ESCALATED = "TASK_ESCALATED"
    TRAIN_COMPLETE = "TRAIN_COMPLETE"
    TRAIN_FAILED = "TRAIN_FAILED"
    AGENT_SLEEP = "AGENT_SLEEP"
    WAKE = "WAKE"
    MEMORY_SUMMARY = "MEMORY_SUMMARY"
    MEMORY_SUMMARY_ACK = "MEMORY_SUMMARY_ACK"
    REVIEW_REQUEST = "REVIEW_REQUEST"
    REVIEW_RESULT = "REVIEW_RESULT"
    GIT_COMMIT_REQUEST = "GIT_COMMIT_REQUEST"
    GIT_COMMIT_DONE = "GIT_COMMIT_DONE"

    COLLAB_STARTED = "COLLAB_STARTED"
    PLAN_READY = "PLAN_READY"
    POISON_EVENT_DETECTED = "POISON_EVENT_DETECTED"
    TASK_CONFIRMED = "TASK_CONFIRMED"
    BATCH_COMPLETE = "BATCH_COMPLETE"
    COLLAB_FINISHED = "COLLAB_FINISHED"


# ── 事件类型注册表: 默认优先级 + payload 字段 schema ─────────────────


EVENT_REGISTRY: dict[str, dict[str, Any]] = {
    # ── 任务类 ──
    "TASK_CREATED": {
        "priority": 4,
        "source": "用户/Main",
        "consumer": "Scheduler",
        "required": ["task_id", "title"],

        #   assignee_template — Scheduler spawn 的模板 (coding/research/experiment)
        #   agent_id — 发起 agent (worker 挂到其名下)
        #   worker_type / project — 派发上下文

        "optional": [
            "description", "parent_id", "success_criteria",
            "assignee_template", "agent_id", "worker_type", "project",
            "plan_id", "collab_id", "batch_id", "cost_tier", "accept",
            "requeue_count",  # 42 P5-12: rate limit 缓排重投次数 (超上限放弃, 防无限循环)
        ],
    },
    "TASK_PHASE_COMPLETE": {
        "priority": 2,
        "source": "任意 agent",
        "consumer": "Memory Manager (22  触发记忆更新) + Main (39  阶段5 回收)",
        "required": ["task_id", "agent", "phase", "summary"],

        # C14 (2026-08-12): reason — 终止/失败原因 (如 "killed", 依赖断裂标记) — 登记补进
        "optional": ["checkpoint_path", "self_check", "artifacts", "result_summary",
                     "success", "collab_id", "accept_progress", "actual_cost", "reason"],
    },
    "AGENT_FAILED": {
        "priority": 5,
        "source": "agent",
        "consumer": "Main (24  B 上交三件套) + 协作编排器 (39  阶段6 依赖断裂)",
        "required": ["task_id", "agent", "failure_summary", "reflection", "confidence", "attempts"],
        "optional": ["collab_id"],
    },

    "TASK_ESCALATED": {
        "priority": 5,
        "source": "Scheduler (权限拒绝时)",
        "consumer": "Main (重派/记录在案)",
        "required": ["task_id", "from_agent", "template", "reason"],
        "optional": ["title", "description", "collab_id"],
    },
    # ── 训练/监控类 ──
    "TRAIN_COMPLETE": {
        "priority": 4,
        "source": "外部 watcher",
        "consumer": "experiment_agent",
        "required": ["job_id", "log_path", "checkpoint", "run_id"],
        "optional": [],
    },
    "TRAIN_FAILED": {
        "priority": 5,
        "source": "外部 watcher",
        "consumer": "experiment_agent",
        "required": ["job_id", "log_path", "exit_code"],
        "optional": ["stderr_tail"],
    },
    # ── 休眠/唤醒类 (25 Timer) ──
    "AGENT_SLEEP": {
        "priority": 2,
        "source": "agent",
        "consumer": "Scheduler",
        "required": ["agent", "reason", "check_cmd", "duration_s"],
        "optional": ["wait_event"],
        "wake_at": True,  # 需要 wake_at 字段
    },
    "WAKE": {
        "priority": 4,
        "source": "Scheduler timer",
        "consumer": "休眠 agent",
        "required": ["agent", "check_cmd", "reason", "sleep_event_id"],
        "optional": [],
    },

    "MEMORY_SUMMARY": {
        "priority": 3,
        "source": "任意 agent",
        "consumer": "Memory Manager (串行消费 = 写锁)",
        "required": ["summary"],
        # summary — agent 简短总结 (一句话/几句, 不写分类/评级/tags — 提炼权归 Manager)
        # workflow_from_seq/workflow_to_seq — 本次执行轨迹的 bus seq 区间 (Manager 拉取

        # trigger — "auto" (任务结束自动) | "manual" (agent 主动上报)
        # context_hint — 可选: 手动上报时 agent 想补充的上下文 (自动上报时忽略)
        "optional": ["workflow_from_seq", "workflow_to_seq", "trigger", "context_hint"],
    },
    "MEMORY_SUMMARY_ACK": {
        "priority": 1,
        "source": "Memory Manager",
        "consumer": "source agent",
        "required": ["orig_event_id"],
        "optional": ["entry_id", "final_importance", "level", "conflict", "reason"],
    },
    # ── 评审类 (23 多数决) ──
    "REVIEW_REQUEST": {
        "priority": 1,
        "source": "Manager",
        "consumer": "Scheduler (23  空闲时消费)",
        "capability": "review",
        "required": ["entry", "entry_type", "context", "kb_refs", "round_limit"],

        # 42 P5-4 (2026-08-04): exclude_agents — 本协作执行过任务的 worker 不得评审自己
        "optional": ["collab_id", "exclude_agents"],
    },
    "REVIEW_RESULT": {
        "priority": 3,
        "source": "评审小组",
        "consumer": "Manager",
        "required": ["request_id", "verdict", "votes", "minority"],

        "optional": ["undecided", "defer_to_main", "collab_id"],

        # Manager 改名/多实例 → target 失效，回退 capability: commit（drain 已声明）
    },


    "GIT_COMMIT_REQUEST": {
        "priority": 3,
        "source": "任意 agent",
        "consumer": "Main (39 : commit 唯一负责人 main/Human)",
        "capability": "commit",
        "required": ["commit_msg"],
        "optional": ["files", "expected_files", "reason"],
    },
    "GIT_COMMIT_DONE": {
        "priority": 1,
        "source": "Main",
        "consumer": "source agent",
        "required": ["orig_event_id", "status"],
        "optional": ["commit_hash", "committed_files", "missing_files", "reason"],
    },

    "COLLAB_STARTED": {
        "priority": 4,
        "source": "main/用户",
        "consumer": "planner (39  阶段1 分解)",
        # 42 P1-2: capability=planning → 定向路由给 planner pipeline (非 main 同步分解)
        "capability": "planning",
        "required": ["collab_id", "goal", "project"],
        "optional": ["budget_estimate", "origin", "title"],
    },
    "PLAN_READY": {
        "priority": 4,
        "source": "planner",
        "consumer": "main (编排器 — 收到计划后进入人确认/分批)",
        "target": "main",
        "required": ["collab_id", "plan"],
        "optional": ["budget_estimate"],
    },
    "TASK_CONFIRMED": {
        "priority": 4,
        "source": "Human(UI) (39  阶段2 人确认)",
        "consumer": "main (编排器)",
        "required": ["collab_id", "plan", "decisions"],
        "optional": ["confirmed_by"],
    },
    "BATCH_COMPLETE": {
        "priority": 3,
        "source": "main",
        "consumer": "main (编排器 — 批次屏障推进)",
        "required": ["collab_id", "batch_id", "completed", "failed"],
        "optional": [],
    },
    "COLLAB_FINISHED": {
        "priority": 3,
        "source": "main",
        "consumer": "memory_manager/人类 (39  阶段8 归档可见)",
        "required": ["collab_id", "summary", "archive_path", "review_verdict"],
        "optional": ["final"],
    },

    "POISON_EVENT_DETECTED": {
        "priority": 5,
        "source": "任意 Agent",
        "consumer": "直接 Manager (上报链)",
        "capability": "coordinate",
        "required": ["raw_event_id", "raw_type", "error"],
        "optional": ["attempted_fix", "from_agent"],
    },
}

# payload 字段全量（用于过滤未知字段时的白名单）
KNOWN_PAYLOAD_FIELDS = sorted({
    f
    for spec in EVENT_REGISTRY.values()
    for f in spec["required"] + spec["optional"]
})


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Event:
    """事件信封 (29  统一格式)。

    id 形如 evt_0001; seq 是 SQLite 内部自增 rowid（id 由 seq 派生）。
    """

    type: str = ""
    source: str = ""
    priority: int = 3
    payload: dict[str, Any] = field(default_factory=dict)
    target: str | None = None
    capability: str | None = None
    ts: str = field(default_factory=_now_iso)
    wake_at: str | None = None
    wait_event: str | None = None

    #   human_request/agent_delegate/agent_delta...); type = 29 域事件类型 (20 个, 无域事件时 = 协议类型)。
    #   System Bus 只看信封字段 (target/priority/source) 路由, 消费者按 type/event_type 处理。
    protocol_type: str | None = None
    reply_to: str | None = None

    project: str = ""
    # 内部字段（不属信封，bus 管理）
    id: str | None = None
    seq: int | None = None
    status: str = "pending"

    def to_envelope(self) -> dict[str, Any]:
        """信封 = 29  规定的字段（不含内部字段）。"""
        env: dict[str, Any] = {
            "type": self.type,
            "source": self.source,
            "priority": self.priority,
            "payload": self.payload,
            "ts": self.ts,
        }
        if self.id:
            env["id"] = self.id
        if self.target:
            env["target"] = self.target
        if self.capability:
            env["capability"] = self.capability
        if self.wake_at:
            env["wake_at"] = self.wake_at
        if self.wait_event:
            env["wait_event"] = self.wait_event

        if self.protocol_type:
            env["protocol_type"] = self.protocol_type
        if self.reply_to:
            env["reply_to"] = self.reply_to
        return env

    def to_row(self) -> dict[str, Any]:
        """存库字段（envelope + status）。"""
        row = self.to_envelope()
        row["status"] = self.status
        return row

    @classmethod
    def from_envelope(cls, data: dict[str, Any]) -> "Event":
        known = {
            "type", "source", "priority", "payload", "target", "capability",
            "ts", "wake_at", "wait_event", "id", "status",
            "protocol_type", "reply_to",
        }
        return cls(**{k: v for k, v in data.items() if k in known})


class EventValidationError(ValueError):
    """事件信封/字段不符合 29 注册表。"""


def validate_event(evt: Event) -> None:
    """校验事件是否符合 29 注册表。不符合抛 EventValidationError。

    校验点:
      1. type 必须是注册过的类型
      2. source 必填
      3. priority 1-5
      4. payload 是 dict 且必填字段齐全
      5. payload 字段必须在注册表的 known 集合内（防打错名字）
    """
    if evt.type not in EVENT_REGISTRY:
        raise EventValidationError(
            f"未注册的事件类型: {evt.type!r}。新增事件必须先登记于 29 。"
        )
    if not evt.source:
        raise EventValidationError("信封缺少 source（谁发的）。")

    if not (1 <= evt.priority <= 5):
        raise EventValidationError(f"priority 必须在 1-5，收到 {evt.priority!r}。")

    if not isinstance(evt.payload, dict):
        raise EventValidationError(f"payload 必须是 dict，收到 {type(evt.payload).__name__}。")

    spec = EVENT_REGISTRY[evt.type]
    for req in spec["required"]:
        if req not in evt.payload:
            raise EventValidationError(
                f"{evt.type} payload 缺少必填字段 {req!r}（29 : {spec['required']}）。"
            )

    if spec.get("wake_at") and not evt.wake_at:
        raise EventValidationError(
            f"{evt.type} 是定时事件，信封必须带 wake_at（29 ）。"
        )

    allowed = set(spec["required"] + spec["optional"])
    for key in evt.payload:
        if key not in allowed:
            raise EventValidationError(
                f"{evt.type} payload 出现未定义字段 {key!r}（29  只定义 {sorted(allowed)}）。"
            )


def make_event(type_: str, source: str, payload: dict[str, Any],
               *, priority: int | None = None, target: str | None = None,
               capability: str | None = None, wake_at: str | None = None,
               wait_event: str | None = None,
               project: str | None = None) -> Event:
    """构造并校验一个事件（publish 前调用）。


    发布方不必显式传 capability（如 REVIEW_REQUEST=review / GIT_COMMIT_REQUEST=commit）。

    project (2026-08-16): 显式继承项目隔离字段 — 曾 ACK 不带 project → 项目
    main (project 严格过滤) 跳过 → 永久 pending 孤儿。回执类事件应继承原事件 project。
    """
    spec = EVENT_REGISTRY.get(type_, {})
    evt = Event(
        type=type_,
        source=source,
        payload=payload,
        priority=priority if priority is not None else spec.get("priority", 3),
        target=target,
        capability=capability if capability is not None else spec.get("capability"),
        wake_at=wake_at,
        wait_event=wait_event,
        project=project,
    )
    validate_event(evt)
    return evt
