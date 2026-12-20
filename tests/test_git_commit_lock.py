
#
# 覆盖:
#   1. make_event 自动应用注册表 capability (commit → 定向路由到唯一 commit 负责人)
#   2. commit 成功: add + commit + GIT_COMMIT_DONE(committed, hash, committed_files)
#   3. S13 完整性检查: expected_files 缺文件 → rejected + missing_files
#   4. 空 files/空 commit_msg → rejected
#   5. 路径安全: 绝对路径 / .. / 反斜杠 → rejected
#   6. drain 集成: GIT_COMMIT_REQUEST → commit → DONE 回 source + ack
#   7. rejected 不阻塞 drain: 后续 MEMORY_SUMMARY 仍被处理
#   8. daemon: run_until 处理提交 + stop_event 停止循环

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.events.git_commit_lock import GitCommitPipeline
from src.events.memory_write_lock import MemoryWritePipeline
from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event
from src.memory.memory_manager import MemoryManager
from src.tools.safe_exec import run_safe


# ═══════════════════════════════════════════════════════
# 夹具
# ═══════════════════════════════════════════════════════

@pytest.fixture
def repo(tmp_path):
    """一个真实 git 仓库（含初始 commit，保证 HEAD 存在）。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *args: run_safe(["git", *args], cwd=repo, allowlist=frozenset({"git"}))
    git("init", "-b", "main")
    git("config", "user.email", "daemon@local")
    git("config", "user.name", "GitWriteLock")
    (repo / "README.md").write_text("# repo\n", encoding="utf-8")
    git("add", "README.md")
    r = git("commit", "-m", "init")
    assert r.returncode == 0, r.stderr
    return repo


@pytest.fixture
def stack(tmp_path, repo):
    """ MF3 (39 ): git 写锁归 main — GitCommitPipeline 独立于 MemoryWritePipeline。"""
    bus = SQLiteEventBus(tmp_path / "bus.db")
    manager = MemoryManager(base_path=str(tmp_path / "memory"))
    git_pipe = GitCommitPipeline(bus, consumer_id="main", repo_root=repo)
    return bus, manager, git_pipe, git_pipe.handler


def _commit_request(bus, source="coding_agent", commit_msg="feat: 修复 payload 匹配",
                    files=None, expected_files=None):
    return bus.publish(make_event("GIT_COMMIT_REQUEST", source, {
        "commit_msg": commit_msg,
        "files": files or [],
        "expected_files": expected_files or [],
    }))


# ═══════════════════════════════════════════════════════
# 1. 注册表 capability 自动应用
# ═══════════════════════════════════════════════════════

def test_make_event_applies_registry_capability():
    """29  GIT_COMMIT_REQUEST capability=commit → make_event 自动带出（注册表是路由权威）。"""
    evt = make_event("GIT_COMMIT_REQUEST", "coding_agent",
                     {"commit_msg": "m", "files": ["a.py"]})
    assert evt.capability == "commit"


def test_routing_commit_capability_only_commit_consumer(tmp_path, repo):
    """capability=commit 定向路由: 只有 main（commit 负责人）可见 (29  + MF3)。"""
    bus = SQLiteEventBus(tmp_path / "bus.db")
    (repo / "new.py").write_text("x = 1\n", encoding="utf-8")
    _commit_request(bus, files=["new.py"])
    assert len(bus.consume("main", capabilities={"commit"})) == 1   # main 能接
    assert bus.consume("memory_manager", capabilities={"memory"}) == []  # memory pipe 不偷
    assert bus.consume("scheduler", capabilities={"scheduler", "review"}) == []  # 不偷


# ═══════════════════════════════════════════════════════
# 2. commit 成功
# ═══════════════════════════════════════════════════════

def test_commit_success_and_done(stack, repo):
    bus, _, _, handler = stack
    (repo / "feature.py").write_text("def f():\n    return 42\n", encoding="utf-8")
    evt = _commit_request(bus, files=["feature.py"], expected_files=["feature.py"])

    decision = handler.process(evt)
    assert decision.action == "committed"
    assert decision.commit_hash  # 非空
    assert decision.committed_files == ["feature.py"]

    done = handler.publish_done(evt, decision)
    assert done.type == "GIT_COMMIT_DONE"
    assert done.target == "coding_agent"
    assert done.payload["status"] == "committed"
    assert done.payload["commit_hash"] == decision.commit_hash

    # 真实验证: HEAD 是本次 commit
    log = run_safe(["git", "log", "-1", "--format=%s"],
                   cwd=repo, allowlist=frozenset({"git"}))
    assert "修复 payload 匹配" in log.stdout


# ═══════════════════════════════════════════════════════
# 3. S13 完整性检查
# ═══════════════════════════════════════════════════════

def test_missing_expected_file_rejected(stack, repo):
    """22e0d68 事故教训: expected_files 声称产出但工作区没有 → 拒绝 commit (S13)。"""
    bus, _, _, handler = stack
    (repo / "real.py").write_text("x = 1\n", encoding="utf-8")  # real.py 存在
    evt = _commit_request(bus, files=["real.py"],
                          expected_files=["real.py", "missing.py"])

    decision = handler.process(evt)
    assert decision.action == "rejected"
    assert "missing.py" in decision.missing_files
    assert "real.py" not in decision.missing_files  # 存在的文件不报缺


def test_uncommitted_change_not_committed_when_expected_missing(stack, repo):
    """文件存在但未在 status 里（已提交过、当前 clean）→ 也判缺（无可提交变更）。"""
    bus, _, _, handler = stack
    # README.md 已提交且 clean → 不在 porcelain 输出里
    evt = _commit_request(bus, files=["README.md"], expected_files=["README.md"])
    decision = handler.process(evt)
    assert decision.action == "rejected"
    assert decision.missing_files == ["README.md"]


def test_untracked_dir_file_covered_by_s13(stack, repo):
    """新建目录（porcelain 只显示 '?? dir/'，不展开内部文件）→ 内部文件不应被误判缺失。

    回归: 未跟踪目录前缀匹配（git status 不逐条列出目录内文件）。
    """
    bus, _, _, handler = stack
    (repo / "newpkg").mkdir()
    (repo / "newpkg" / "mod.py").write_text("def m():\n    pass\n", encoding="utf-8")

    evt = _commit_request(bus, files=["newpkg/mod.py"], expected_files=["newpkg/mod.py"])
    decision = handler.process(evt)
    assert decision.action == "committed"
    assert decision.committed_files == ["newpkg/mod.py"]


# ═══════════════════════════════════════════════════════
# 4. 空 files / 空 commit_msg
# ═══════════════════════════════════════════════════════

def test_no_files_rejected(stack):
    bus, _, _, handler = stack
    evt = _commit_request(bus, files=[], expected_files=[])
    decision = handler.process(evt)
    assert decision.action == "rejected"
    assert "files" in decision.reason


def test_empty_commit_msg_rejected(stack, repo):
    bus, _, _, handler = stack
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    evt = _commit_request(bus, commit_msg="   ", files=["a.py"])
    decision = handler.process(evt)
    assert decision.action == "rejected"
    assert "commit_msg" in decision.reason


# ═══════════════════════════════════════════════════════
# 5. 路径安全 (CMD_SAFE: 防提交仓库外文件)
# ═══════════════════════════════════════════════════════

@pytest.mark.parametrize("bad_path", [
    "/etc/passwd",          # 绝对路径
    "C:\\Windows\\x.py",    # Windows 绝对路径/反斜杠
    "../outside.py",        # 越界相对路径
    "a/b/../../escape.py",  # .. 段
    "-r",                   # flag 注入形态
])
def test_bad_paths_rejected(stack, bad_path):
    bus, _, _, handler = stack
    evt = _commit_request(bus, files=[bad_path])
    decision = handler.process(evt)
    assert decision.action == "rejected"
    assert bad_path in decision.missing_files  # 非法路径在 missing_files 中返回


# ═══════════════════════════════════════════════════════
# 6. drain 集成 — 写锁 pipeline 串行消费
# ═══════════════════════════════════════════════════════

def test_drain_commits_and_acks(stack, repo):
    bus, _, pipe, _ = stack
    (repo / "fix.py").write_text("def fix():\n    pass\n", encoding="utf-8")
    _commit_request(bus, source="coding_agent", files=["fix.py"], expected_files=["fix.py"])

    assert pipe.drain() == 1
    assert bus.stats()["by_status"]["done"] == 1  # 请求已 ack

    # GIT_COMMIT_DONE 直连回 source
    done = bus.consume("coding_agent", capabilities=set())
    assert [e.type for e in done] == ["GIT_COMMIT_DONE"]
    assert done[0].payload["status"] == "committed"
    assert done[0].payload["committed_files"] == ["fix.py"]


def test_rejected_done_carries_missing_files(stack, repo):
    bus, _, pipe, _ = stack
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _commit_request(bus, source="planner", files=["a.py"],
                    expected_files=["a.py", "ghost.py"])
    pipe.drain()

    done = bus.consume("planner", capabilities=set())[0]
    assert done.payload["status"] == "rejected"
    assert done.payload["missing_files"] == ["ghost.py"]
    assert "S13" in done.payload.get("reason", "")


# ═══════════════════════════════════════════════════════
# 7. rejected 不阻塞 drain（后续 MEMORY_SUMMARY 仍被处理）
# ═══════════════════════════════════════════════════════

def test_rejected_commit_does_not_block_memory_write(stack, repo):
    """MF3: git/memory 两 pipeline 独立 — commit 拒绝不影响 memory 写。"""
    bus, manager, git_pipe, _ = stack
    _commit_request(bus, source="coding_agent", files=["nope.py"])  # 缺文件 → rejected
    assert git_pipe.drain() == 1  # commit 处理（拒绝）
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {
        "summary": "问题：commit 缺文件被拒；方案：补齐 expected_files 再提交",
        "trigger": "manual",
    }))
    mem_pipe = MemoryWritePipeline(manager, bus)
    assert mem_pipe.drain() == 1  # memory 入库
    result = manager.query(keywords=["commit"], limit=5)
    assert result.total == 1
    # 拒绝的 commit 请求 ack(failed) 留审计
    assert bus.stats()["by_status"]["failed"] == 1


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_daemon_run_until_processes_events(tmp_path, repo):
    from src.agent.registry import AgentRegistry
    from src.agent.runtime import AgentRuntime
    from src.agent.review import ReviewPanel
    from src.daemon import EventBusDaemon

    bus = SQLiteEventBus(tmp_path / "bus.db")
    manager = MemoryManager(base_path=str(tmp_path / "memory"))
    mem_pipe = MemoryWritePipeline(manager, bus, repo_root=repo)
    git_pipe = GitCommitPipeline(bus, consumer_id="main", repo_root=repo)
    registry = AgentRegistry(db_path=tmp_path / "reg.db",
                             checkpoint_root=tmp_path / "ckpt")
    runtime = AgentRuntime(bus, registry, ReviewPanel(registry, bus))
    daemon = EventBusDaemon(runtime, pipelines=[mem_pipe, git_pipe],
                            poll_interval=0.05)

    (repo / "daemon.py").write_text("x = 1\n", encoding="utf-8")
    _commit_request(bus, source="coding_agent", files=["daemon.py"],
                    expected_files=["daemon.py"])
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {
        "summary": "daemon 跑通事件循环",
    }))

    assert daemon.run_until(1.0) >= 2  # commit + memory 都处理

    done = bus.consume("coding_agent", capabilities=set())
    assert any(e.type == "GIT_COMMIT_DONE" and e.payload["status"] == "committed"
               for e in done)
    log = run_safe(["git", "-C", str(repo), "log", "-1", "--format=%s"],
                   allowlist=frozenset({"git"}))
    assert "payload" in log.stdout  # 默认 commit_msg 已提交


def test_daemon_stop_event_stops_loop(tmp_path):
    import threading

    from src.agent.registry import AgentRegistry
    from src.agent.runtime import AgentRuntime
    from src.agent.review import ReviewPanel
    from src.daemon import EventBusDaemon
    from src.events.memory_write_lock import MemoryWritePipeline
    from src.events.sqlite_bus import SQLiteEventBus
    from src.memory.memory_manager import MemoryManager

    stop = threading.Event()
    bus = SQLiteEventBus(tmp_path / "bus.db")
    manager = MemoryManager(base_path=str(tmp_path / "memory"))
    pipe = MemoryWritePipeline(manager, bus)
    registry = AgentRegistry(db_path=tmp_path / "reg.db",
                             checkpoint_root=tmp_path / "ckpt")
    runtime = AgentRuntime(bus, registry, ReviewPanel(registry, bus))
    daemon = EventBusDaemon(runtime, pipelines=[pipe], stop_event=stop,
                            poll_interval=0.05)
    stop.set()
    assert daemon.run() == 0  # stop 已 set → 立即退出
