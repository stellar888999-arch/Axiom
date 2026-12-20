"""


规则: 所有 agent (含 worker) 可只读工作区全量数据 — 其他 agent 工作内容 (checkpoint/五态/最近任务)
      + agent tree + 右栏 6 项 (Memory/Tasks/Experiments/Transfer/Workflow/Request)。


只读工具 → ToolRegistry → /api/tools/execute (X-Agent-Token 鉴权) → can_direct_use 校验。
权限: permissions.yaml 所有角色 direct_use 加这些工具名。
实现: 函数内延迟 import store (避免与 api_server 循环依赖), 直接读 Python 内部 (不走 HTTP)。
"""

from __future__ import annotations

from typing import Any

from src.paths import PROJECT_ROOT
from .base import BaseTool, ToolRegistry, ToolResult
from .tool_spec import ToolSpec, ToolCapability, ToolCategory

# 统一只读 capability (元数据用; /api/tools/execute 校验按工具名, 不受 capability 影响)
_WORKSPACE_READ = "workspace_read"


def _registry():
    """AgentRegistry — 与 daemon/api_server 同库 (state/agent_registry.db)。

    P3-10 (2026-08-06): 曾 CWD 相对 "state/..." — 换 CWD 启动读写错目录 (双实例撕裂)。
    """
    from src.agent.registry import AgentRegistry
    reg = AgentRegistry(db_path=PROJECT_ROOT / "state/agent_registry.db",
                        checkpoint_root=PROJECT_ROOT / "state/checkpoints")
    reg.reload()  # 跨进程可见性: daemon spawn 后刷新
    return reg


def _agent_public(a) -> dict:
    return {
        "id": a.id, "name": a.name, "template_id": a.template_id,
        "role": a.role, "pool": a.pool.value, "manager_id": a.manager_id,
        "status": a.status.value, "model_hint": a.model_hint,
        "last_active": a.last_active, "wake_at": a.wake_at,
    }


# ═══════════════════════════════════════════════════════════════
# agent_tree — 左栏 Agent 树 (main → 管理层 → worker, manager_id 层级)
# ═══════════════════════════════════════════════════════════════

class AgentTreeTool(BaseTool):
    name = "agent_tree"
    description = "读取项目 Agent 树 (层级: main → 管理层 → worker)"
    spec = ToolSpec(
        name="agent_tree",
        description="Read the project's agent tree (hierarchy by manager_id). "
                    "Returns main → management → workers structure with status.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.CODE,
        input_schema={"type": "object", "properties": {}, "required": []},
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> Any:
        try:
            reg = _registry()
            by_id: dict[str, dict] = {}
            roots: list[dict] = []
            for a in reg.list_agents():
                d = _agent_public(a)
                d["children"] = []
                by_id[a.id] = d
            for a in reg.list_agents():
                d = by_id[a.id]
                mgr = a.manager_id
                if mgr and mgr in by_id:
                    by_id[mgr]["children"].append(d)
                else:
                    roots.append(d)
            return ToolResult.ok({"count": len(by_id), "tree": roots})
        except Exception as exc:
            return ToolResult.fail(f"agent_tree 失败: {exc}")


# ═══════════════════════════════════════════════════════════════
# agent_state — 任意 agent 的 checkpoint / 五态 / 最近任务 (读全透明)
# ═══════════════════════════════════════════════════════════════

class AgentStateTool(BaseTool):
    name = "agent_state"
    description = "读取任意 agent 的工作状态 (checkpoint/五态/最近任务/manager/下属)"
    spec = ToolSpec(
        name="agent_state",
        description="Read any agent's working state: checkpoint (key conclusions/todo/task_state), "
                    "status, manager, children, recent task. Read-transparent across all agents.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {"agent_id": {"type": "string", "description": "目标 agent id (如 main_1, coding_2)"}},
            "required": ["agent_id"],
        },
        permissions=("readonly",),
    )

    def execute(self, agent_id: str = "", **kwargs) -> Any:
        if not agent_id:
            return ToolResult.fail("agent_id 必填")
        try:
            reg = _registry()
            a = reg.get(agent_id)
            if a is None:
                return ToolResult.fail(f"agent 不存在: {agent_id} (用 agent_tree 查真实 id)")
            cp = reg.load_checkpoint(agent_id)
            children = [_agent_public(c) for c in reg.list_agents()
                        if c.manager_id == agent_id]
            out = {"agent": _agent_public(a), "children": children}
            if cp:
                out["checkpoint"] = {
                    "task_state": cp.get("task_state"),
                    "todo": cp.get("todo"),
                    "key_conclusions": (cp.get("key_conclusions") or [])[:20],
                    "memory_retrieval_keys": cp.get("memory_retrieval_keys"),
                }
            # 上下文余量 (2026-08-05 用户拍板全 1M): limit=模型窗口, used=最近任务 usage (checkpoint)
            try:
                from src.deepseek.model_capabilities import get_model_capabilities
                _m = {"pro": "deepseek-v4-pro", "flash": "deepseek-flash",
                      "reasoner": "deepseek-reasoner"}.get(a.model_hint, "deepseek-flash")
                limit = get_model_capabilities(_m).context_window
                used = 0
                if cp:
                    u = cp.get("last_task_usage") or {}
                    used = int(u.get("total_tokens") or u.get("total_cost") or 0)
                out["context"] = {"limit": limit, "used": used,
                                  "remaining": max(0, limit - used),
                                  "pct": round(used / limit * 100, 2) if limit else 0}
            except Exception:
                pass
            return ToolResult.ok(out)
        except Exception as exc:
            return ToolResult.fail(f"agent_state 失败: {exc}")


# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════

class AgentInboxTool(BaseTool):
    name = "agent_inbox"
    description = "读取某 agent 收件箱 (worker 汇报/请求, state/reports/<id>.jsonl)"

    spec = ToolSpec(
        name="agent_inbox",
        description="Read an agent's inbox: worker reports/requests sent to it via report_result/"
                    "request_manager (39 c). Read-only — see what your sub-agents reported.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {"agent_id": {"type": "string", "description": "目标 agent id (如 main_1, research_1)"}},
            "required": ["agent_id"],
        },
        permissions=("readonly",),
    )

    def execute(self, agent_id: str = "", **kwargs) -> Any:
        if not agent_id:
            return ToolResult.fail("agent_id 必填")
        try:
            from src.agent.inbox import read_inbox
            inbox = read_inbox(agent_id, 50)
            if not inbox:
                return ToolResult.ok({"agent_id": agent_id, "inbox": [], "note": "收件箱为空"})
            return ToolResult.ok({"agent_id": agent_id, "inbox": inbox})
        except Exception as exc:
            return ToolResult.fail(f"agent_inbox 失败: {exc}")


# ═══════════════════════════════════════════════════════════════
# memory_read — 右栏 Memory (L0-L3)
# ═══════════════════════════════════════════════════════════════

class MemoryReadTool(BaseTool):
    name = "memory_read"
    description = "读取 Memory 库 (L0-L3, 按关键词/level)"
    spec = ToolSpec(
        name="memory_read",
        description="Query the project Memory library (levels 0-3) by keyword/level. "
                    "Read-only — writing goes through memory_manager.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.PAPER,
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "关键词检索 (可为空取全部)"},
                "level": {"type": "integer", "description": "Level 过滤 (0-3)"},
                "limit": {"type": "integer", "description": "返回条数上限", "default": 50},
            },
            "required": [],
        },
        permissions=("readonly",),
    )

    def execute(self, query: str = "", level: int | None = None,
                limit: int = 50, **kwargs) -> Any:
        try:

            #   memory (Path(project)/"memory"); 框架级 (无项目) → 项目根 memory。
            #   _project 由 executor 注入 (caller_agent.project, LLM 不可伪造)。
            project = str(kwargs.get("_project") or "").strip()
            from pathlib import Path as _Path
            base = str(_Path(project) / "memory") if project \
                else str(PROJECT_ROOT / "memory")
            from src.memory.memory_manager import MemoryManager
            mgr = MemoryManager(base_path=base)
            if query.strip():
                res = mgr.query(keywords=query.strip()[:40], limit=limit)
                entries = [
                    {"level": e.level.value, "title": e.title, "content": (e.content or "")[:200]}
                    for e in res.entries[:limit]
                ]
                return ToolResult.ok({"query": query, "count": len(entries), "entries": entries})
            from src.server.api_server import MemoryAdapter
            items = MemoryAdapter().list_entries(project=project, level=level, limit=limit)
            return ToolResult.ok({"count": len(items), "entries": items[:limit]})
        except Exception as exc:
            return ToolResult.fail(f"memory_read 失败: {exc}")


# ═══════════════════════════════════════════════════════════════
# task_list — 右栏 Tasks
# ═══════════════════════════════════════════════════════════════

class TaskListTool(BaseTool):
    name = "task_list"
    description = "读取任务队列 (状态/优先级过滤)"
    spec = ToolSpec(
        name="task_list",
        description="List the project task queue (filter by status/priority). Read-only.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {
                "status": {"type": "string", "description": "状态过滤 (pending/running/completed/…)"},
                "priority": {"type": "string", "description": "优先级过滤 (P0/P1/P2/P3)"},
                "limit": {"type": "integer", "description": "返回条数上限", "default": 50},
            },
            "required": [],
        },
        permissions=("readonly",),
    )

    def execute(self, status: str = "", priority: str = "", limit: int = 50, **kwargs) -> Any:
        try:
            from src.server.api_server import TaskAdapter
            tasks = TaskAdapter().list_tasks(project="", status=status, priority=priority)
            return ToolResult.ok({"count": len(tasks), "tasks": tasks[:limit]})
        except Exception as exc:
            return ToolResult.fail(f"task_list 失败: {exc}")


# ═══════════════════════════════════════════════════════════════
# experiment_read — 右栏 Experiments
# ═══════════════════════════════════════════════════════════════

class ExperimentReadTool(BaseTool):
    name = "experiment_read"
    description = "读取实验状态/指标"
    spec = ToolSpec(
        name="experiment_read",
        description="List experiments with status and metrics. Read-only — "
                    "launching/training goes through experiment worker.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.EXPERIMENT,
        input_schema={
            "type": "object",
            "properties": {"status": {"type": "string", "description": "状态过滤"}},
            "required": [],
        },
        permissions=("readonly",),
    )

    def execute(self, status: str = "", **kwargs) -> Any:
        try:
            from src.server.api_server import ExperimentAdapter
            items = ExperimentAdapter().list_experiments(project="", status=status)
            return ToolResult.ok({"count": len(items), "experiments": items[:50]})
        except Exception as exc:
            return ToolResult.fail(f"experiment_read 失败: {exc}")


# ═══════════════════════════════════════════════════════════════
# transfer_read — 右栏 Transfer (patterns + hypotheses)
# ═══════════════════════════════════════════════════════════════

class TransferReadTool(BaseTool):
    name = "transfer_read"
    description = "读取跨项目经验模式 (Patterns) 与待验证假设 (Hypotheses)"
    spec = ToolSpec(
        name="transfer_read",
        description="Read cross-project experience patterns (PatternStore) and pending "
                    "hypotheses. Read-only — borrow/validate flows stay elsewhere.",
        capability=_WORKSPACE_READ,
        category=ToolCategory.PAPER,
        input_schema={
            "type": "object",
            "properties": {"project": {"type": "string", "description": "按项目过滤"}},
            "required": [],
        },
        permissions=("readonly",),
    )

    def execute(self, project: str = "", **kwargs) -> Any:
        try:
            from src.server.api_server import get_transfer_components
            store, loop = get_transfer_components()
            if project.strip():
                patterns = [p.to_dict() for p in store.query_by_project(project.strip())]
            else:
                patterns = [p.to_dict() for p in store.list_all()]
            hyps = [h.to_dict() for h in loop._pending_hypotheses.values()]
            return ToolResult.ok({"patterns": patterns[:50], "hypotheses": hyps[:50]})
        except Exception as exc:
            return ToolResult.fail(f"transfer_read 失败: {exc}")


# ═══════════════════════════════════════════════════════════════
# 注册 (base.py 末尾调用)
# ═══════════════════════════════════════════════════════════════

def register_workspace_read_tools() -> None:
    ToolRegistry.register(AgentTreeTool())
    ToolRegistry.register(AgentStateTool())
    ToolRegistry.register(AgentInboxTool())
    ToolRegistry.register(MemoryReadTool())
    ToolRegistry.register(TaskListTool())
    ToolRegistry.register(ExperimentReadTool())
    ToolRegistry.register(TransferReadTool())
