# Smoke test — 验证核心模块可导入且基本功能正常

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_agent_controller(tmp_path):
    """Agent Controller 核心流程测试"""
    from src.agent_controller import AgentController, Task, TaskPriority, TaskStatus
    from src.memory.memory_manager import MemoryManager
    from src.worker.base import BaseWorker

    class _StubWorker(BaseWorker):
        """stub worker — CodingWorker 已废弃 (N8/M4: 不再伪造成功, 明确报错)。
        本测试验证 AgentController 流程本身 (retrieve→select→run→update→DONE)。"""
        worker_type = "coding"

        def run(self, task, context):
            return {"status": "ok", "task_id": getattr(task, "id", None)}

    # 创建组件 (H14: 用 tmp_path 隔离, 不污染生产 memory/)
    memory = MemoryManager(base_path=str(tmp_path))
    worker = _StubWorker()
    controller = AgentController(memory=memory, workers=[worker])

    # 创建任务
    task = Task(
        id="test_001",
        title="Smoke Test",
        description="Verify controller basic flow",
        priority=TaskPriority.P2,
        worker_type="coding",
    )

    # 执行
    result = controller.execute(task)

    assert task.status == TaskStatus.DONE, f"Expected DONE, got {task.status}"
    assert result is not None
    assert result["status"] == "ok"
    print("  ✅ Agent Controller: execute() → DONE")


def test_memory_manager(tmp_path):
    """Memory Manager 读写测试"""
    from src.memory.memory_manager import MemoryManager, MemoryEntry, MemoryType, MemoryLevel

    # H14: 用 tmp_path 隔离, 不污染生产 memory/
    memory = MemoryManager(base_path=str(tmp_path))

    # 写入
    entry = MemoryEntry(
        id="test_entry",
        type=MemoryType.FACT,
        level=MemoryLevel.CORE,
        title="Test Entry",
        content="This is a test memory entry",
        importance=0.8,
        tags=["test"],
    )
    memory.save(entry)

    # 查询
    result = memory.query(tags=["test"])
    assert result.total > 0, "Expected at least 1 result"
    assert result.entries[0].title == "Test Entry"
    print(f"  ✅ Memory Manager: save + query ({result.total} results, {result.query_time_ms:.1f}ms)")

    # 清理 (H14: 指向 tmp_path)
    entry_file = tmp_path / "core" / "test_entry.json"
    assert entry_file.exists(), "测试条目未落盘"
    entry_file.unlink()


def test_task_manager(tmp_path):
    """Task Manager CRUD 测试"""
    from src.task_manager.task_manager import TaskManager, TaskState

    # H14: 用 tmp_path 隔离, 不污染生产 memory/
    tm = TaskManager(storage_path=str(tmp_path / "_test_tasks.json"))

    # Create
    task = tm.create("Test Task", "Testing CRUD operations")
    assert task.state == TaskState.CREATED

    # Start
    tm.start(task.id)
    task = tm.get(task.id)
    assert task.state == TaskState.RUNNING
    assert task is not None

    # Complete
    tm.complete(task.id)
    task = tm.get(task.id)
    assert task.state == TaskState.COMPLETED
    assert task is not None

    print(f"  ✅ Task Manager: create → start → complete")

    # 清理 (H14: 指向 tmp_path)
    task_file = tmp_path / "_test_tasks.json"
    assert task_file.exists(), "任务文件未落盘"
    task_file.unlink()


def test_tool_registry():
    """Tool Registry 测试"""
    from src.tools.base import ToolRegistry

    tools = ToolRegistry.list_tools()
    assert "git" in tools
    assert "shell" in tools
    assert "python" in tools

    # Git status
    result = ToolRegistry.execute("git", command="status", path=".")
    assert result.success, f"Git status failed: {result.error}"
    print(f"  ✅ Tool Registry: {len(tools)} tools registered | git status OK")


def test_worker_routing(tmp_path):
    """Worker 路由测试"""
    from src.agent_controller import AgentController, Task, TaskPriority
    from src.memory.memory_manager import MemoryManager
    from src.worker.base import CodingWorker, ResearchWorker, ExperimentWorker

    # P2 (2026-08-06): tmp_path 隔离 — 曾写生产 memory/
    memory = MemoryManager(base_path=str(tmp_path / "memory"))
    workers = [CodingWorker(), ResearchWorker(), ExperimentWorker()]
    controller = AgentController(memory=memory, workers=workers)

    # 每种 Worker 类型都应该被正确路由
    task_coding = Task(id="t1", title="Code", description="test", worker_type="coding", priority=TaskPriority.P2)
    task_research = Task(id="t2", title="Research", description="test", worker_type="research", priority=TaskPriority.P2)
    task_experiment = Task(id="t3", title="Experiment", description="test", worker_type="experiment", priority=TaskPriority.P2)

    w = controller._select_worker(task_coding)
    assert w is not None and w.worker_type == "coding"
    w = controller._select_worker(task_research)
    assert w is not None and w.worker_type == "research"
    w = controller._select_worker(task_experiment)
    assert w is not None and w.worker_type == "experiment"

    # 未知 worker type
    task_unknown = Task(id="t4", title="Unknown", description="test", worker_type="unknown", priority=TaskPriority.P2)
    w = controller._select_worker(task_unknown)
    assert w is None

    print("  ✅ Worker Routing: coding/research/experiment → routed | unknown → None")


if __name__ == "__main__":
    print("\n🔬 Running Smoke Tests...\n")

    test_agent_controller()
    test_memory_manager()
    test_task_manager()
    test_tool_registry()
    test_worker_routing()

    print("\n🏆 All smoke tests passed!\n")
