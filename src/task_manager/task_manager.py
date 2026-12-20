"""
Task Manager — 长期任务连续性管理

解决 Coding Agent 最致命的问题: 换 session 就失忆。

功能:
- 创建任务 (含状态快照)
- 恢复任务 (从上次中断点继续)
- 记录历史 (完整的任务执行链)
"""

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class TaskState(Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskCheckpoint:
    """任务检查点 — 用于中断恢复"""

    task_id: str
    step: int
    state_snapshot: dict[str, Any]  # 序列化后的关键状态
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ManagedTask:
    """一个受管理的长期任务"""

    id: str
    title: str
    description: str
    state: TaskState = TaskState.CREATED
    priority: str = "p2"  # p0-p3
    worker_type: str = "coding"
    progress: dict[str, Any] = field(default_factory=dict)  # e.g. {"epoch": 50, "phase": "training"}
    checkpoints: list[TaskCheckpoint] = field(default_factory=list)
    history: list[str] = field(default_factory=list)  # 状态变更日志
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class TaskManager:
    """
    长期任务管理器。

    V0.1: 文件系统存储 (JSON)
    后续可升级为 SQLite 或 Redis。
    """

    def __init__(self, storage_path: str | Path = "memory/core/tasks.json"):
        self.storage_path = Path(storage_path)
        self._tasks: dict[str, ManagedTask] = {}
        self._load()

    # ── CRUD ──────────────────────────────────────────────

    def create(self, title: str, description: str = "", **kwargs) -> ManagedTask:
        """创建新任务"""
        task_id = f"task_{int(time.time())}_{title[:20].replace(' ', '_')}"
        task = ManagedTask(id=task_id, title=title, description=description, **kwargs)
        self._tasks[task_id] = task
        task.history.append(f"{datetime.now().isoformat()}: CREATED")
        self._save()
        return task

    def get(self, task_id: str) -> ManagedTask | None:
        return self._tasks.get(task_id)

    def list_tasks(self, state: TaskState | None = None) -> list[ManagedTask]:
        tasks = list(self._tasks.values())
        if state:
            tasks = [t for t in tasks if t.state == state]
        return sorted(tasks, key=lambda t: t.updated_at, reverse=True)

    def update(self, task_id: str, **kwargs) -> ManagedTask | None:
        """更新任务属性"""
        task = self._tasks.get(task_id)
        if task is None:
            return None
        for k, v in kwargs.items():
            if hasattr(task, k):
                setattr(task, k, v)
        task.updated_at = datetime.now().isoformat()
        self._save()
        return task

    def delete(self, task_id: str) -> bool:
        if task_id in self._tasks:
            del self._tasks[task_id]
            self._save()
            return True
        return False

    # ── 状态机 ──────────────────────────────────────────

    def start(self, task_id: str) -> ManagedTask | None:
        task = self._tasks.get(task_id)
        if task and task.state in (TaskState.CREATED, TaskState.PAUSED):
            task.state = TaskState.RUNNING
            task.updated_at = datetime.now().isoformat()
            task.history.append(f"{datetime.now().isoformat()}: RUNNING")
            self._save()
        return task

    def pause(self, task_id: str) -> ManagedTask | None:
        task = self._tasks.get(task_id)
        if task and task.state == TaskState.RUNNING:
            task.state = TaskState.PAUSED
            task.updated_at = datetime.now().isoformat()
            task.history.append(f"{datetime.now().isoformat()}: PAUSED")
            self._save()
        return task

    def complete(self, task_id: str) -> ManagedTask | None:
        task = self._tasks.get(task_id)
        if task:
            task.state = TaskState.COMPLETED
            task.updated_at = datetime.now().isoformat()
            task.history.append(f"{datetime.now().isoformat()}: COMPLETED")
            self._save()
        return task

    def fail(self, task_id: str, reason: str = "") -> ManagedTask | None:
        task = self._tasks.get(task_id)
        if task:
            task.state = TaskState.FAILED
            task.metadata["fail_reason"] = reason
            task.updated_at = datetime.now().isoformat()
            task.history.append(f"{datetime.now().isoformat()}: FAILED — {reason}")
            self._save()
        return task

    # ── Checkpoint ───────────────────────────────────────

    def save_checkpoint(self, task_id: str, step: int, snapshot: dict) -> TaskCheckpoint | None:
        """保存检查点，用于中断恢复"""
        task = self._tasks.get(task_id)
        if task is None:
            return None
        cp = TaskCheckpoint(task_id=task_id, step=step, state_snapshot=snapshot)
        task.checkpoints.append(cp)
        task.progress["last_checkpoint"] = step
        task.updated_at = datetime.now().isoformat()
        self._save()
        return cp

    def get_latest_checkpoint(self, task_id: str) -> TaskCheckpoint | None:
        task = self._tasks.get(task_id)
        if task and task.checkpoints:
            return task.checkpoints[-1]
        return None

    # ── 持久化 ──────────────────────────────────────────

    @staticmethod
    def _serialize(obj: Any) -> Any:
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, "__dataclass_fields__"):
            return {k: TaskManager._serialize(v) for k, v in asdict(obj).items()}
        return obj

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        data = {tid: self._serialize(t) for tid, t in self._tasks.items()}
        self.storage_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load(self) -> None:
        if self.storage_path.exists():
            try:
                data = json.loads(self.storage_path.read_text(encoding="utf-8"))
                for tid, tdata in data.items():
                    if isinstance(tdata.get("state"), str):
                        tdata["state"] = TaskState(tdata["state"])
                    # 重建 ManagedTask，处理嵌套的 Checkpoint
                    cps = []
                    for cp_data in tdata.pop("checkpoints", []):
                        cps.append(TaskCheckpoint(**cp_data))
                    tdata["checkpoints"] = cps
                    self._tasks[tid] = ManagedTask(**tdata)
            except (json.JSONDecodeError, TypeError):
                self._tasks = {}

    def get_summary(self) -> dict:
        """获取任务总览"""
        states = {}
        for t in self._tasks.values():
            states[t.state.value] = states.get(t.state.value, 0) + 1
        return {
            "total": len(self._tasks),
            "by_state": states,
            "active": [t.id for t in self._tasks.values() if t.state == TaskState.RUNNING],
        }
