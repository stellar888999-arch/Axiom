"""
Agent Controller — 核心控制层

职责: 接收任务 → 加载上下文 → 调度 Worker → 管理任务状态 → 触发 Memory 更新

这是整个系统的中枢。它不执行具体工作，而是协调 Memory、Task、Worker 三个子系统。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

# ── Task Definition ──────────────────────────────────────────


class TaskPriority(Enum):
    P0 = "p0"  # 阻塞/紧急
    P1 = "p1"  # 本周核心
    P2 = "p2"  # 本周可做
    P3 = "p3"  # 后续


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    """一个可执行的任务单元"""

    id: str
    title: str
    description: str
    priority: TaskPriority = TaskPriority.P2
    status: TaskStatus = TaskStatus.PENDING
    worker_type: str = "coding"  # coding | research | experiment
    context_keys: list[str] = field(default_factory=list)  # 需要加载的 Memory 键
    constraints: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None


# ── Worker Protocol ───────────────────────────────────────────


class Worker(Protocol):
    """Worker 接口 — 所有 Worker 必须实现"""

    worker_type: str

    def run(self, task: Task, context: dict[str, Any]) -> Any: ...

    def can_handle(self, task: Task) -> bool: ...


# ── Memory Protocol ───────────────────────────────────────────


class MemorySystem(Protocol):
    """Memory 系统接口"""

    def retrieve(self, task: Task) -> dict[str, Any]: ...

    def update(self, result: Any, task: Task) -> None: ...

    def query(self, keywords: list[str], limit: int = 10) -> list[dict]: ...


# ── Controller ────────────────────────────────────────────────


@dataclass
class AgentController:
    """
    核心控制层。

    使用方式:
        controller = AgentController(memory=..., workers=[...])
        result = controller.execute(task)
    """

    memory: MemorySystem
    workers: list[Worker]
    max_retries: int = 3

    def execute(self, task: Task) -> Any:
        """执行一个任务: 加载上下文 → 路由 Worker → 执行 → 更新 Memory"""
        task.status = TaskStatus.RUNNING

        context = self.memory.retrieve(task)

        worker = self._select_worker(task)
        if worker is None:
            task.status = TaskStatus.FAILED
            task.error = f"No worker found for type: {task.worker_type}"
            return None

        for attempt in range(self.max_retries):
            try:
                result = worker.run(task, context)
                task.result = result
                task.status = TaskStatus.DONE
                break
            except Exception as e:
                if attempt == self.max_retries - 1:
                    task.status = TaskStatus.FAILED
                    task.error = str(e)
                    raise
                context["_retry"] = {"attempt": attempt + 1, "error": str(e)}

        self.memory.update(task.result, task)

        return task.result

    def _select_worker(self, task: Task) -> Worker | None:
        """根据 task.worker_type 路由到合适的 Worker"""
        for w in self.workers:
            if w.can_handle(task):
                return w
        return None

    def get_status(self) -> dict:
        """获取当前控制器状态"""
        return {
            "workers": [w.worker_type for w in self.workers],
            "memory": type(self.memory).__name__,
        }
