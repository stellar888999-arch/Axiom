"""事件总线 — IEventBus 接口 + SQLite 生产实现 (21  / 29 / 31)。

用法:
    bus = SQLiteEventBus("state/event_bus.db")
    evt = make_event("MEMORY_SUMMARY", "coding_agent", {...})
    bus.publish(evt)
    events = bus.consume("memory_manager", capabilities={"memory"})
    # ... 处理 ...
    bus.ack("memory_manager", events[-1].id)
"""

from .interface import IEventBus
from .sqlite_bus import SQLiteEventBus, build_bus
from .types import (
    EVENT_REGISTRY,
    Event,
    EventType,
    EventValidationError,
    make_event,
    validate_event,
)

__all__ = [
    "IEventBus",
    "SQLiteEventBus",
    "build_bus",
    "Event",
    "EventType",
    "EVENT_REGISTRY",
    "EventValidationError",
    "make_event",
    "validate_event",
]
