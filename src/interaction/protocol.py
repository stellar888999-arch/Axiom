"""Interaction Layer 通信协议 (L4) — StandardEvent + EventType (7 协议类型)。


  - StandardEvent.type (7 个) = L4 通信协议层 — 谁在跟谁通信。
      决定 Interaction Layer 如何处理 (路由策略、前端渲染卡片)。
  - 29 域事件类型 (20 个) = L3 业务域层 — 发生了什么。
      在 StandardEvent.payload.event_type 内，字段 schema 由 29_EVENT_REGISTRY.md 定义。
  - 两层都流经 System Bus，Bus 只看信封字段 (target/priority/source) 路由和校验，
      不解析 payload.event_type。消费者 (Agent/前端) 按 event_type match 处理逻辑。


  human_request   → (无域事件, 人的原始输入)
  agent_delegate  → TASK_CREATED / COLLAB_STARTED / REVIEW_REQUEST / GIT_COMMIT_REQUEST
  agent_report    → TASK_PHASE_COMPLETE / PLAN_READY / BATCH_COMPLETE / COLLAB_FINISHED
                    / AGENT_FAILED / REVIEW_RESULT / GIT_COMMIT_DONE
  system_event    → TRAIN_COMPLETE / TRAIN_FAILED / WAKE / MEMORY_SUMMARY / MEMORY_SUMMARY_ACK
                    / TASK_ESCALATED / AGENT_SLEEP
  tool_result     → (工具执行结果)
  approval        → TASK_CONFIRMED
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EventType(Enum):
    """L4 通信协议类型 (01_ARCHITECTURE ) — 谁在跟谁通信。"""

    human_request = "human_request"    # 人的输入
    agent_delegate = "agent_delegate"  # Agent 派发/委托
    agent_report = "agent_report"      # Agent 汇报结果
    agent_delta = "agent_delta"        # D7: Agent 流式 delta 片段 (逐 chunk 推送)
    system_event = "system_event"      # 系统/外部触发
    tool_result = "tool_result"        # 工具执行结果
    approval = "approval"              # 人确认



DOMAIN_TO_PROTOCOL: dict[str, str] = {
    # agent_delegate
    "TASK_CREATED": "agent_delegate",
    "COLLAB_STARTED": "agent_delegate",
    "REVIEW_REQUEST": "agent_delegate",
    "GIT_COMMIT_REQUEST": "agent_delegate",
    # agent_report
    "TASK_PHASE_COMPLETE": "agent_report",
    "PLAN_READY": "agent_report",
    "BATCH_COMPLETE": "agent_report",
    "COLLAB_FINISHED": "agent_report",
    "AGENT_FAILED": "agent_report",
    "REVIEW_RESULT": "agent_report",
    "GIT_COMMIT_DONE": "agent_report",
    # system_event
    "TRAIN_COMPLETE": "system_event",
    "TRAIN_FAILED": "system_event",
    "WAKE": "system_event",
    "MEMORY_SUMMARY": "system_event",
    "MEMORY_SUMMARY_ACK": "system_event",
    "TASK_ESCALATED": "system_event",
    "AGENT_SLEEP": "system_event",
    # approval
    "TASK_CONFIRMED": "approval",
}

# 反向: 协议类型 → 可承载的域事件 (供校验/文档)
PROTOCOL_TO_DOMAIN: dict[str, set[str]] = {}
for _dom, _proto in DOMAIN_TO_PROTOCOL.items():
    PROTOCOL_TO_DOMAIN.setdefault(_proto, set()).add(_dom)
PROTOCOL_TO_DOMAIN.setdefault("human_request", set())
PROTOCOL_TO_DOMAIN.setdefault("tool_result", set())


def protocol_for_domain(domain_type: str) -> str:
    """域事件类型 → 通信协议类型 (未知域事件默认 system_event)。"""
    return DOMAIN_TO_PROTOCOL.get(domain_type, "system_event")


@dataclass
class StandardEvent:
    """统一消息协议 (01_ARCHITECTURE ) — Interaction Layer 的通信信封。

    字段:
      id         — uuid
      source     — agent_id | "human" | "system"
      target     — agent_id (Manager 接收) | group_id
      type       — 通信协议类型 (7 个 EventType, 含 D7 agent_delta)
      priority   — 1-5, 5=最高 (人消息=3, Manager派发=2, worker汇报=1, 系统告警=4)
      payload    — {content, ...} 自由字段; 含域事件时带 event_type
      timestamp  — float (unix)
      reply_to   — 关联事件 id, 用于追踪
    """

    source: str
    target: str | None
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)
    priority: int = 3
    id: str = ""
    timestamp: float = 0.0
    reply_to: str | None = None

    project: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = uuid.uuid4().hex
        if not self.timestamp:
            self.timestamp = time.time()
        if isinstance(self.type, str):
            self.type = EventType(self.type)
        if self.payload is None:
            self.payload = {}

    # ── 序列化 ────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StandardEvent":
        known = {"source", "target", "type", "payload", "priority", "id",
                 "timestamp", "reply_to"}
        return cls(**{k: v for k, v in data.items() if k in known})


# ═══════════════════════════════════════════════════════════════
# 与 System Bus 域事件 (29 注册表 Event) 的互转
# ═══════════════════════════════════════════════════════════════

# 协议类型本身可作为类型存储（无对应域事件时，如 human_request）
_PROTOCOL_TYPES = {e.value for e in EventType}


def _iso_from_ts(timestamp: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")


def _ts_from_iso(ts: str) -> float:
    from datetime import datetime

    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.timestamp()
    except (ValueError, TypeError):
        return time.time()


def to_bus_event(se: StandardEvent) -> Any:
    """StandardEvent → 总线域事件 (入 System Bus 前转换, 29 v0.4  合并存储)。

    转换规则:
      - se.type (协议) → evt.protocol_type
      - payload.event_type (域事件, 若有) → evt.type
      - 无域事件 (human_request/tool_result) → evt.type = 协议类型本身


    返回的事件可直接 bus.publish()（现有发布路径不变，消费者按 evt.type 处理兼容）。
    """
    from src.events.types import EVENT_REGISTRY, Event

    payload = dict(se.payload or {})
    domain_type = payload.pop("event_type", None)
    capability = payload.pop("capability", None)
    wake_at = payload.pop("wake_at", None)
    wait_event = payload.pop("wait_event", None)

    has_project_key = "project" in payload
    raw_project = payload.pop("project", None)
    project = raw_project or getattr(se, "project", "") or ""
    if has_project_key and raw_project is not None:

        # pop 后回填原始值, 校验通过的同时信封 project 也已提升。
        payload["project"] = raw_project

    # B9 (2026-08-06): 域事件 capability 默认值从注册表补 — 发布方没显式传时,
    #   用 29 注册表声明的 capability (COLLAB_STARTED→planning / REVIEW_REQUEST→review /
    #   GIT_COMMIT_REQUEST→commit)。此前 None → 无路由广播给所有 agent,
    #   协作事件 (TASK_CREATED/COLLAB_STARTED 等) 退化为广播。make_event 已有此逻辑,
    #   publish_standard (to_bus_event) 路径缺失。
    if capability is None and domain_type:
        capability = EVENT_REGISTRY.get(domain_type, {}).get("capability")

    return Event(
        type=str(domain_type or se.type.value),
        source=se.source,
        priority=se.priority,
        payload=payload,
        target=se.target,
        capability=capability,
        ts=_iso_from_ts(se.timestamp),
        wake_at=wake_at,
        wait_event=wait_event,
        protocol_type=se.type.value if domain_type else None,
        reply_to=se.reply_to,
        project=project,
        id=se.id,
    )


def from_bus_event(evt: Any) -> StandardEvent:
    """总线域事件 → StandardEvent (前端/消费端包装, 29 v0.4 )。

    反向: evt.type (域) → payload.event_type; evt.protocol_type (协议) → se.type。
    旧事件无 protocol_type → 从 DOMAIN_TO_PROTOCOL 推导。


    曾 `evt.type not in _PROTOCOL_TYPES` 对 tool_result 为 False → 不重建 event_type →
    前端收到 payload.event_type=None → tool_result 渲染成 system_event 卡。
    修复: 有 protocol_type (域事件路径, 如 tool_result→system_event) 也重建 event_type。
    """
    payload = dict(evt.payload or {})
    if evt.type not in _PROTOCOL_TYPES or evt.protocol_type:
        # 域事件 → 标注 event_type + 补信封字段
        payload["event_type"] = evt.type
        if evt.capability:
            payload["capability"] = evt.capability
        if evt.wake_at:
            payload["wake_at"] = evt.wake_at
        if evt.wait_event:
            payload["wait_event"] = evt.wait_event

    if evt.protocol_type:
        protocol = evt.protocol_type
    elif evt.type in _PROTOCOL_TYPES:
        protocol = evt.type  # 已是协议类型 (human_request 等无域事件)
    else:
        protocol = protocol_for_domain(evt.type)
    # R12 (2026-08-06): poison protocol — 曾 EventType(protocol) 对非法 protocol_type
    #   (损坏 DB / 未来版本枚举) 抛 ValueError → GroupBus.drain 抛 → 不 ack → 游标
    #   不推进 → 同事件反复 drain 死循环卡死 agent。兜底 system_event + _corrupt 标记
    #   (消费端可见异常, 但不再崩)。
    try:
        ptype = EventType(protocol)
    except ValueError:
        ptype = EventType.system_event
        payload = dict(payload)
        payload["_corrupt"] = True
        payload["_corrupt_protocol"] = str(protocol)
    return StandardEvent(
        source=evt.source,
        target=evt.target,
        type=ptype,
        payload=payload,
        priority=evt.priority,
        id=evt.id or "",
        timestamp=_ts_from_iso(evt.ts),
        reply_to=evt.reply_to,
        project=getattr(evt, "project", "") or "",
    )
