"""




                其他 agent 产出文件后发 GIT_COMMIT_REQUEST 事件，不自行 commit。
  原则 3 (S13): commit 前完整性检查 — git status --porcelain 核对 expected_files，
                缺文件 → 拒绝 commit（22e0d68 漏 stage 教训）。




  （shell=False 恒真 + executable 白名单）。args 由确定性代码构造，
  LLM 只提供 commit_msg（单个 argv，无注入面）和文件清单（`--` 分隔防 flag 注入）。

流水线 (收到 GIT_COMMIT_REQUEST):
    ├─ 1. 解析 & 校验      → commit_msg / files / expected_files
    ├─ 2. 路径安全         → 拒绝绝对路径 / .. / 反斜杠
    ├─ 3. S13 完整性检查   → git status --porcelain 核对 expected_files，缺 → 拒绝
    ├─ 4. stage            → git add -- <files>（files 为空则用 expected_files）
    ├─ 5. commit           → git commit -m <msg>（失败 → 拒绝，带 stderr）
    ├─ 6. 返回确认         → GIT_COMMIT_DONE 回 source（committed / rejected + missing_files）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .interface import IEventBus
from .types import Event, make_event

from ..tools.safe_exec import run_safe

# 本处理器只调用白名单内 git 子命令（status/add/commit/rev-parse）。
# 破坏性/状态切换类（reset/clean/rebase/checkout/merge…）不在 GIT_ALLOWLIST — 归人工审批 (S14)。
GIT_EXEC: frozenset[str] = frozenset({"git"})


@dataclass
class CommitDecision:
    """一条 GIT_COMMIT_REQUEST 的处理结果。"""

    action: str  # "committed" | "rejected"
    commit_hash: str = ""
    committed_files: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    reason: str = ""


class GitCommitHandler:
    """Git 写锁 — commit 处理器（ MF3: main 是唯一 commit 负责人, 39  修正 28 ）。

    Args:
        bus: 事件总线（SQLiteEventBus）

        repo_root: git 仓库根目录（默认当前工作目录）
        timeout: git 子命令超时秒数
    """

    def __init__(self, bus: IEventBus, consumer_id: str = "main",
                 repo_root: str | Path | None = None, timeout: int = 120):
        self.bus = bus
        self.consumer_id = consumer_id
        self.repo_root = Path(repo_root) if repo_root else Path.cwd()
        self.timeout = timeout

    # ── 处理入口 ──────────────────────────────────────────

    def process(self, event: Event) -> CommitDecision:
        """处理单条 GIT_COMMIT_REQUEST → 提交决策（含 S13 完整性检查）。"""
        payload = event.payload

        # 1. 解析 & 校验
        commit_msg = str(payload.get("commit_msg", "")).strip()
        if not commit_msg:
            return self._reject([], "commit_msg 为空，拒绝 commit")
        files = list(payload.get("files") or [])
        expected = list(payload.get("expected_files") or [])
        if not files and not expected:
            return self._reject([], "未指定 files / expected_files，无可提交内容")

        # 2. 路径安全 — 拒绝绝对路径 / .. / 反斜杠（防提交仓库外文件）
        bad = [p for p in (files + expected) if not self._is_safe_path(p)]
        if bad:
            return self._reject(bad, f"非法文件路径（绝对路径 / .. / 反斜杠）: {bad}")

        # 3. S13 完整性检查 — expected_files 必须都处于待提交状态
        status = run_safe(["git", "status", "--porcelain"],
                          cwd=self.repo_root, timeout=self.timeout, allowlist=GIT_EXEC)
        if status.error or status.returncode != 0:
            return self._reject([], f"git status 失败: {status.stderr or status.error}")
        status_paths = self._porcelain_paths(status.stdout)
        check_list = expected or files
        # 注意: git status 对未跟踪目录只显示 "?? dir/"（不展开内部文件）→ 用目录前缀匹配
        missing = [f for f in check_list if not self._is_covered(f, status_paths)]
        if missing:
            return self._reject(missing,
                                f"S13 完整性检查不通过 — 缺少待提交文件: {missing}")

        # 4. stage — `-f` 强制 add：文件可能被 .gitignore 忽略但确属产出
        #    （42 P5-1: state/collab_archive/ 协作归档产物）。`--` 分隔防 flag 注入。
        to_commit = files or expected
        add = run_safe(["git", "add", "-f", "--", *to_commit],
                       cwd=self.repo_root, timeout=self.timeout, allowlist=GIT_EXEC)
        if add.error or add.returncode != 0:
            return self._reject([], f"git add 失败: {add.stderr or add.error}")

        # 5. commit — commit_msg 作为单个 argv（shell=False，无注入面）
        cm = run_safe(["git", "commit", "-m", commit_msg],
                      cwd=self.repo_root, timeout=self.timeout, allowlist=GIT_EXEC)
        if cm.returncode != 0:
            return self._reject([], f"git commit 失败: {cm.stderr or cm.error}")

        # 6. 取 commit hash
        rev = run_safe(["git", "rev-parse", "HEAD"],
                       cwd=self.repo_root, timeout=self.timeout, allowlist=GIT_EXEC)
        commit_hash = rev.stdout.strip() if rev.returncode == 0 else ""
        return CommitDecision(action="committed", commit_hash=commit_hash,
                              committed_files=to_commit)

    def publish_done(self, event: Event, decision: CommitDecision) -> Event:
        """回 GIT_COMMIT_DONE 给 source agent (29 )。

        committed → status="committed" + commit_hash + committed_files
        rejected  → status="rejected" + missing_files + reason（缺文件/失败原因，供重试）
        """
        payload: dict[str, Any] = {"orig_event_id": event.id, "status": decision.action}
        if decision.action == "committed":
            payload["commit_hash"] = decision.commit_hash
            payload["committed_files"] = decision.committed_files
        else:
            payload["missing_files"] = decision.missing_files
            if decision.reason:
                payload["reason"] = decision.reason
        return self.bus.publish(make_event(
            "GIT_COMMIT_DONE",
            source=self.consumer_id,
            priority=1,
            target=event.source,  # 直连回 source agent
            payload=payload,
        ))

    # ── 工具 ──────────────────────────────────────────────

    @staticmethod
    def _reject(missing_files: list[str], reason: str) -> CommitDecision:
        return CommitDecision(action="rejected", missing_files=missing_files,
                              reason=reason)

    @staticmethod
    def _is_safe_path(path: str) -> bool:
        """路径安全: 非绝对、无 .. 段、无反斜杠（Windows 分隔符会逃出仓库语义）。"""
        p = str(path)
        if p.startswith(("/", "\\", "~/")) or Path(p).is_absolute():
            return False
        if "\\" in p or ".." in p.split("/"):
            return False
        return bool(p.strip()) and not p.startswith("-")

    def _is_covered(self, path: str, status_paths: set[str]) -> bool:
        """expected 文件是否处于可提交状态。

        三种可提交态:
          1. 精确匹配 status 条目（已修改/新增/未跟踪普通文件）
          2. 位于未跟踪目录条目内（porcelain 对目录只显示 "?? dir/"）
          3. gitignored 但磁盘存在且未被跟踪的新文件（42 P5-1: 协作归档产物 —

        """
        if path in status_paths:
            return True
        if any(path.startswith(p) for p in status_paths if p.endswith("/")):
            return True
        return self._is_ignored_new_file(path)

    def _is_ignored_new_file(self, path: str) -> bool:
        """gitignored 但磁盘存在且未被跟踪的新文件 → 判为可提交（force-add）。

        区分"已跟踪且 clean"（如 README.md 已提交 → 无可提交变更, 判缺）:
          已跟踪文件 git ls-files 会列出 → 不算覆盖, S13 仍拒。
        """
        if not (self.repo_root / path).exists():
            return False
        ls = run_safe(["git", "ls-files", "--", path],
                      cwd=self.repo_root, timeout=self.timeout, allowlist=GIT_EXEC)
        if ls.error or ls.returncode != 0:
            return False
        return path not in (ls.stdout or "").splitlines()

    @staticmethod
    def _porcelain_paths(status_out: str) -> set[str]:
        """解析 `git status --porcelain` 输出 → 处于待提交状态的文件路径集。

        每行形如 "XY <path>"（XY=状态码）。R 重命名 → 取目标路径；引号路径 → 去引号。
        """
        paths: set[str] = set()
        for line in status_out.splitlines():
            if len(line) < 4:
                continue
            p = line[3:]
            if " -> " in p:
                p = p.split(" -> ", 1)[1]  # R: 旧路径 -> 新路径 → 取新路径
            if p.startswith('"') and p.endswith('"'):
                p = p[1:-1]
            if p:
                paths.add(p)
        return paths


class GitCommitPipeline:
    """Git 写锁 pipeline — main 消费者的串行 commit 处理 (39 )。


    与 MemoryWritePipeline 各自独立游标（memory 写 / git 提交是两套共享状态，

    """

    def __init__(self, bus: IEventBus, consumer_id: str = "main",
                 repo_root: str | Path | None = None, timeout: int = 120):
        self.bus = bus
        self.consumer_id = consumer_id
        self.handler = GitCommitHandler(bus, consumer_id=consumer_id,
                                        repo_root=repo_root, timeout=timeout)

    def drain(self, limit: int = 20) -> int:
        """消费一批 GIT_COMMIT_REQUEST（capability=commit 定向路由到 main）→ 提交。"""
        events = self.bus.consume(self.consumer_id,
                                  capabilities={"commit"},
                                  event_types={"GIT_COMMIT_REQUEST"}, limit=limit)
        processed = 0
        for evt in events:
            if evt.type != "GIT_COMMIT_REQUEST":
                continue
            try:
                decision = self.handler.process(evt)
                self.handler.publish_done(evt, decision)
                # committed → done; rejected → ack(failed) 留审计（DONE 已告知 requester）
                self.bus.ack(self.consumer_id, evt.id,
                             failed=(decision.action != "committed"))
                processed += 1
            except Exception:
                self.bus.ack(self.consumer_id, evt.id, failed=True)
        return processed
