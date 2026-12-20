"""Agent Runtime — Registry v1.0 (21 ) + 评审小组 (23) + Scheduler (21 /)。

用法:
    registry = AgentRegistry("state/agent_registry.db")
    main = registry.register_core("main", "主协调")
    coder = registry.spawn_worker("coding", "代码手", manager_id=main.id)
    registry.transition(coder.id, AgentStatus.RUNNING)

    panel = ReviewPanel(registry, bus)
    runtime = AgentRuntime(bus, registry, panel)
    runtime.step()          # 事件驱动: REVIEW_REQUEST→panel / AGENT_SLEEP→WAKE / 路由
"""

from .models import (
    DEFAULT_TEMPLATES,
    TRANSITIONS,
    AgentIdentity,
    AgentPool,
    AgentStatus,
    AgentTemplate,
    VisibilityPolicy,
    checkpoint_entries,
    is_valid_transition,
    load_templates,
)
from .registry import AgentRegistry
from .review import ReviewPanel, default_reasoner
from .runtime import AgentRuntime

__all__ = [
    "AgentRegistry",
    "AgentIdentity",
    "AgentTemplate",
    "AgentStatus",
    "AgentPool",
    "VisibilityPolicy",
    "ReviewPanel",
    "default_reasoner",
    "AgentRuntime",
    "DEFAULT_TEMPLATES",
    "TRANSITIONS",
    "load_templates",
    "is_valid_transition",
    "checkpoint_entries",
]
