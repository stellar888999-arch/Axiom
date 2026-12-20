# 回归测试 — 2026-08-01 调试修复验证
#
# 覆盖本次调试修复的 bug:
#   1. memory_manager: 无效 type/level 枚举值 → ValueError 崩溃 (query/deduplicate)
#   2. api_server TaskAdapter: 未知 task status → order.index() ValueError
#   3. tools GitTool: command.split() 拆坏含空格的引号参数
#
# 全部使用 tmp_path 隔离，不污染真实 memory/ / tasks/。

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ═══════════════════════════════════════════════════════
# 1. memory_manager — 无效枚举值不崩溃
# ═══════════════════════════════════════════════════════

def _write_memory(base: Path, filename: str, data: dict) -> None:
    target = base / "core" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_memory_query_invalid_type_skipped(tmp_path):
    """无效 type 字符串 (MemoryType 不存在的值) 不应让 query() 崩溃"""
    from src.memory.memory_manager import MemoryManager

    mm = MemoryManager(base_path=str(tmp_path))
    _write_memory(tmp_path, "bad_type.json", {
        "id": "bad_type", "type": "not_a_real_type",
        "level": 1, "title": "Bad", "content": "x",
    })

    result = mm.query(limit=10)  # 之前: ValueError 崩溃
    assert result.total == 0  # 坏条目被跳过


def test_memory_query_invalid_level_skipped(tmp_path):
    """无效 level (如 99) 不应让 query() 崩溃"""
    from src.memory.memory_manager import MemoryManager

    mm = MemoryManager(base_path=str(tmp_path))
    _write_memory(tmp_path, "bad_level.json", {
        "id": "bad_level", "type": "fact",
        "level": 99, "title": "Bad", "content": "x",
    })

    result = mm.query(limit=10)
    assert result.total == 0


def test_memory_valid_entry_still_found(tmp_path):
    """合法条目不受影响，仍被检索到"""
    from src.memory.memory_manager import MemoryManager

    mm = MemoryManager(base_path=str(tmp_path))
    _write_memory(tmp_path, "good.json", {
        "id": "good", "type": "fact", "level": 1,
        "title": "Good", "content": "valid entry",
    })
    # 同时放一个坏条目
    _write_memory(tmp_path, "bad.json", {
        "id": "bad", "type": "garbage", "level": 1,
        "title": "Bad", "content": "x",
    })

    result = mm.query(keywords=["valid"], limit=10)
    assert result.total == 1
    assert result.entries[0].id == "good"


def test_memory_deduplicate_invalid_entry_no_crash(tmp_path):
    """deduplicate 遇到无效条目不崩溃"""
    from src.memory.memory_manager import MemoryManager

    mm = MemoryManager(base_path=str(tmp_path))
    _write_memory(tmp_path, "bad.json", {
        "id": "bad", "type": "nonsense", "level": 77,
        "title": "Bad", "content": "x",
    })

    removed = mm.deduplicate()  # 之前: ValueError 崩溃
    assert removed == 0


# ═══════════════════════════════════════════════════════
# 2. api_server TaskAdapter — 未知 status 不崩溃
# ═══════════════════════════════════════════════════════

def test_task_adapter_unknown_status_no_crash(tmp_path):
    """任务状态不在排序表中 (如 waiting) 不应让 list_tasks 崩溃"""
    from src.server.api_server import TaskAdapter

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "tasks.json").write_text(json.dumps([
        {"id": "t1", "title": "normal", "status": "running"},
        {"id": "t2", "title": "waiting-task", "status": "waiting"},  # 未知状态
        {"id": "t3", "title": "done", "status": "done"},
    ]), encoding="utf-8")

    adapter = TaskAdapter()
    tasks = adapter.list_tasks(project=str(tmp_path))  # 之前: ValueError 崩溃
    assert len(tasks) == 3
    # 未知状态排最后
    assert tasks[-1]["id"] == "t2"


def test_task_adapter_retry_unknown_id(tmp_path):
    """retry 不存在的任务返回 ok=False，不崩溃"""
    from src.server.api_server import TaskAdapter

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "tasks.json").write_text(json.dumps([
        {"id": "t1", "title": "a", "status": "failed"},
    ]), encoding="utf-8")

    adapter = TaskAdapter()
    result = adapter.retry("no_such_id", project=str(tmp_path))
    assert result.get("error") is not None  # E2: 统一 error 格式 → {"error": ...}


def test_task_adapter_reads_taskmanager_dict_format(tmp_path):
    """兼容 TaskManager 的 dict 格式 {task_id: {state:...}}，状态归一化"""
    from src.server.api_server import TaskAdapter

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True)
    # TaskManager 序列化格式 (src/task_manager/task_manager.py _save)
    (tasks_dir / "tasks.json").write_text(json.dumps({
        "task_1": {"id": "task_1", "title": "a", "state": "completed", "priority": "p2"},
        "task_2": {"id": "task_2", "title": "b", "state": "created", "priority": "p1"},
        "task_3": {"id": "task_3", "title": "c", "state": "running", "priority": "p2"},
    }), encoding="utf-8")

    adapter = TaskAdapter()
    tasks = adapter.list_tasks(project=str(tmp_path))
    statuses = {t["id"]: t["status"] for t in tasks}
    assert statuses["task_1"] == "done"      # completed → done
    assert statuses["task_2"] == "pending"   # created → pending
    assert statuses["task_3"] == "running"   # 不变
    assert len(tasks) == 3


def test_task_adapter_retry_writes_dict_format(tmp_path):
    """对 TaskManager dict 格式回写 state 字段，不破坏文件格式"""
    from src.server.api_server import TaskAdapter

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "tasks.json").write_text(json.dumps({
        "task_1": {"id": "task_1", "title": "a", "state": "failed", "priority": "p2"},
    }), encoding="utf-8")

    adapter = TaskAdapter()
    result = adapter.retry("task_1", project=str(tmp_path))
    assert result["ok"] is True
    # 文件仍是 dict 格式
    data = json.loads((tasks_dir / "tasks.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["task_1"]["state"] == "created"


# ═══════════════════════════════════════════════════════
# 3. tools GitTool — shlex 保留引号参数
# ═══════════════════════════════════════════════════════

def test_git_tool_shlex_preserves_quoted_args(monkeypatch):
    """git 命令含引号参数 (如 commit -m "msg") 时，参数不被拆坏"""
    from src.tools.base import GitTool

    captured: list = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        class R:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return R()

    monkeypatch.setattr("subprocess.run", fake_run)  # GitTool 内 import subprocess

    tool = GitTool()
    tool.execute(command='log --format="%h %s"', path=".")
    assert captured[0][-1] == "--format=%h %s"  # 引号内空格被保留


# ═══════════════════════════════════════════════════════
# 4. codex_worker — worktree 变更追踪 + 异常兜底
# ═══════════════════════════════════════════════════════

def test_codex_worker_changed_files_uses_diff_base(monkeypatch, tmp_path):
    """worktree 变更追踪必须用 `git diff <base>`（含未提交改动），不是 `diff base HEAD`"""
    from src.worker.codex_worker import CodexWorker, WorktreeContext

    worker = CodexWorker(project_root=".")
    captured: list = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        class R:
            stdout = "a.py\nb.py\n"
            stderr = ""
            returncode = 0
        return R()

    monkeypatch.setattr("subprocess.run", fake_run)
    ctx = WorktreeContext(worktree_path=tmp_path, branch_name="wt", base_commit="abc1234")

    changed = worker._get_changed_files(tmp_path, ctx)
    assert captured[0][-1] == "abc1234"          # git diff <base>
    assert "HEAD" not in captured[0]             # 不能 diff base HEAD
    assert changed == ["a.py", "b.py"]


def test_codex_worker_call_failure_returns_fail(monkeypatch):
    """Codex 调用抛异常 → run() 返回 fail 结果，不传播（保护 parallel_run 并发）"""
    from src.worker.codex_worker import CodexWorker

    worker = CodexWorker(project_root=".")

    def boom(task, work_dir, context_file, process_key=""):
        raise RuntimeError("codex is down")

    monkeypatch.setattr(worker, "_call_codex", boom)

    result = worker.run(task="test task", worktree=False)
    assert result.success is False
    assert "codex is down" in result.error


def test_codex_worker_sdk_uses_real_api(monkeypatch, tmp_path):
    """SDK 调用必须走真实 API: Codex.start_thread → await thread.run → final_response。

    防止回退到虚构的 codex.Client(api_key=...).run(...)。
    """
    import openai_codex_sdk
    from src.worker.codex_worker import CodexWorker

    worker = CodexWorker(project_root=".", api_key="ck-test-key")
    monkeypatch.setattr(worker, "_find_codex_executable", lambda: r"C:\fake\codex.exe")
    captured: dict = {}

    class FakeTurn:
        final_response = "done: fixed"

    class FakeThread:
        async def run(self, input_):
            captured["input"] = input_
            return FakeTurn()

    class FakeCodex:
        def __init__(self, options=None):
            captured["options"] = options

        def start_thread(self, thread_options=None):
            captured["thread_options"] = thread_options
            return FakeThread()

    monkeypatch.setattr(openai_codex_sdk, "Codex", FakeCodex)

    result = worker._call_codex(task="fix the bug", work_dir=tmp_path)
    assert result.success is True
    assert result.output == "done: fixed"

    # Codex 实例: codex_path_override (探测到的二进制) + api_key (显式提供)
    assert captured["options"]["codex_path_override"] == r"C:\fake\codex.exe"
    assert captured["options"]["api_key"] == "ck-test-key"
    # ThreadOptions: work_dir → working_directory, worktree 可写无人值守
    assert captured["thread_options"]["working_directory"] == str(tmp_path)
    assert captured["thread_options"]["sandbox_mode"] == "workspace-write"
    assert captured["thread_options"]["approval_policy"] == "never"
    # Input: list 形式 [{"type": "text", "text": ...}] (normalize_input 遍历 list)
    assert isinstance(captured["input"], list)
    assert captured["input"][0]["type"] == "text"
    assert "fix the bug" in captured["input"][0]["text"]


def test_codex_worker_auth_json_not_overridden(monkeypatch, tmp_path):
    """无显式 api_key 时不得传 api_key (不设 CODEX_API_KEY 覆盖 auth.json)。

    常见环境 (cc-switch 指向 DeepSeek / OpenAI 桌面版):
    凭据在 ~/.codex/auth.json + config.toml，由 CLI 自己读。
    """
    import openai_codex_sdk
    from src.worker.codex_worker import CodexWorker

    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    worker = CodexWorker(project_root=".")  # 无 api_key
    monkeypatch.setattr(worker, "_find_codex_executable", lambda: r"C:\real\codex.exe")
    captured: dict = {}

    class FakeTurn:
        final_response = "ok"

    class FakeThread:
        async def run(self, input_):
            return FakeTurn()

    class FakeCodex:
        def __init__(self, options=None):
            captured["options"] = options

        def start_thread(self, thread_options=None):
            return FakeThread()

    monkeypatch.setattr(openai_codex_sdk, "Codex", FakeCodex)

    result = worker._call_codex(task="fix it", work_dir=tmp_path)
    assert result.success is True
    # 二进制仍被探测并传入
    assert captured["options"]["codex_path_override"] == r"C:\real\codex.exe"
    # 但 api_key / base_url 不传 → CLI 用 ~/.codex/auth.json (cc-switch DeepSeek)
    assert "api_key" not in captured["options"]
    assert "base_url" not in captured["options"]


def test_codex_worker_find_executable_from_env(monkeypatch, tmp_path):
    """二进制探测: 环境变量 CODEX_EXE 优先"""
    from src.worker.codex_worker import CodexWorker

    exe = tmp_path / "codex.exe"
    exe.write_bytes(b"x")

    monkeypatch.delenv("CODEX_EXE", raising=False)
    monkeypatch.delenv("CODEX_PATH", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("CODEX_EXE", str(exe))

    assert CodexWorker._find_codex_executable() == str(exe)


def test_codex_worker_find_executable_localappdata(monkeypatch, tmp_path):
    """二进制探测: LOCALAPPDATA 下 OpenAI/Codex/bin/<hash>/codex.exe (桌面版)"""
    from src.worker.codex_worker import CodexWorker

    bin_root = tmp_path / "OpenAI" / "Codex" / "bin"
    old_dir = bin_root / "aaa111"
    new_dir = bin_root / "bbb222"  # mtime 最新 → 应被选中
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    (old_dir / "codex.exe").write_bytes(b"old")
    (new_dir / "codex.exe").write_bytes(b"new")
    import os as _os
    _os.utime(old_dir / "codex.exe", (1_700_000_000, 1_700_000_000))
    _os.utime(new_dir / "codex.exe", (1_800_000_000, 1_800_000_000))

    monkeypatch.delenv("CODEX_EXE", raising=False)
    monkeypatch.delenv("CODEX_PATH", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    found = CodexWorker._find_codex_executable()
    assert found == str(new_dir / "codex.exe")


def test_codex_worker_api_key_from_codex_env(monkeypatch):
    """api_key 必须从 CODEX_API_KEY 读取 — DeepSeek key 无法驱动 Codex"""
    from src.worker.codex_worker import CodexWorker

    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("CODEX_API_KEY", "ck-env-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-env-key")

    worker = CodexWorker(project_root=".")
    assert worker.api_key == "ck-env-key"  # 不是 DEEPSEEK_API_KEY


# ═══════════════════════════════════════════════════════
# 6. project_bridge — dogfooding 修复回归
# ═══════════════════════════════════════════════════════

def test_bridge_infer_name_em_dash_title(tmp_path):
    """DemoLab 标题带 em-dash ('# DemoLab + π₀.₅ — Agent 入口卡') 也能推断出 DemoLab-VLA"""
    from src.server.project_bridge import ProjectBridge

    bridge = ProjectBridge(agent_root=str(tmp_path))
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(
        "# DemoLab + π₀.₅ — Agent 入口卡\n\n> π₀.₅ → DemoLab 7D 关节控制\n",
        encoding="utf-8",
    )
    assert bridge._infer_project_name(claude_md) == "DemoLab-VLA"


def test_bridge_infer_name_plain_title(tmp_path):
    """无分隔符的普通标题回落为标题本身"""
    from src.server.project_bridge import ProjectBridge

    bridge = ProjectBridge(agent_root=str(tmp_path))
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("# 深圳大学校园网自动登录程序\n\n描述\n", encoding="utf-8")
    assert bridge._infer_project_name(claude_md) == "深圳大学校园网自动登录程序"


def test_bridge_infer_name_fallback_dir(tmp_path):
    """无标题 → 回落为目录名"""
    from src.server.project_bridge import ProjectBridge

    bridge = ProjectBridge(agent_root=str(tmp_path))
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("> 只有引言没有标题\n", encoding="utf-8")
    assert bridge._infer_project_name(claude_md) == tmp_path.name
