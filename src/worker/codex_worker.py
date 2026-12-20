"""
R3 — Codex CLI Worker + Worktree Isolation

Multi-Agent 协作基础层: 每个 coding agent 在独立 git worktree 中运行，
互不干扰，共用同一份 repo 的 object store。



N7 (2026-08-05): 本 Worker 降为 L6 工具层 `codex_exec` tool 的后端
(见 `src/tools/codex_exec.py`) — Codex CLI 与 git/bash/python 平级, 由 coding agent
direct_use 白名单放行, 其余角色委托。

使用方式:
    worker = CodexWorker(project_root=".")
    result = worker.run(task="fix the bug in controller.py",
                        worktree=True,    # git worktree 隔离
                        model="deepseek-flash")
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# FIX-2 (2026-08-05 审查): K-2 真杀 — 已起跑的 Codex 进程注册表 (process_key → Popen)
_process_lock = threading.Lock()
_active_processes: dict[str, subprocess.Popen] = {}


def _register_process(key: str, proc: subprocess.Popen) -> None:
    with _process_lock:
        _active_processes[key] = proc


def _unregister_process(key: str) -> None:
    with _process_lock:
        _active_processes.pop(key, None)


def _kill_process(key: str) -> bool:
    """终止 process_key 对应的 Codex 进程 (Popen.kill, 真杀)。"""
    with _process_lock:
        proc = _active_processes.pop(key, None)
    if proc is None:
        return False
    try:
        proc.kill()
    except Exception:
        pass
    return True


# ═══════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════

@dataclass
class CodexResult:
    """Codex CLI 执行结果"""
    success: bool
    output: str
    error: str = ""
    worktree_path: str | None = None  # 隔离工作区路径
    files_changed: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    model: str = ""
    # 42 P5-10 (2026-08-04): 真实 token/成本回报 — 曾数据结构里就没有 usage 字段,
    #   actual_cost 恒 None, 预算闭环不可能成立。SDK 返回 turn.usage 时尽力捕获。
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorktreeContext:
    """Git worktree 隔离上下文"""
    worktree_path: Path
    branch_name: str
    base_commit: str                # 创建 worktree 时的 HEAD
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ═══════════════════════════════════════════════════════
# CodexWorker
# ═══════════════════════════════════════════════════════

class CodexWorker:
    """Codex CLI Worker — 代码执行 + Git Worktree 隔离。

    每个实例 = 一个隔离的代码执行环境。
    多个 worker 可并发运行在各自的 worktree 中，互不干扰。

    隔离级别:
    - worktree=True: 创建独立 git worktree (完整隔离)
    - worktree=False: 在当前工作目录执行 (开发/调试)
    """

    def __init__(
        self,
        project_root: str | Path = ".",
        model: str = "deepseek-flash",
        api_key: str = "",
        max_tokens: int = 16000,
    ):
        self.project_root = Path(project_root).resolve()
        self.model = model
        # ⚠️ Codex 执行层需要 OpenAI Codex 凭据 (CODEX_API_KEY / CODEX_AUTH_JSON / 设备码登录)。
        #    DeepSeek key (DEEPSEEK_API_KEY) 无法驱动 Codex CLI — 两者是独立的认证体系。
        #    认知层 (DeepSeek 大脑) 与执行层 (Codex) 的 key 各自独立，勿混用。
        self.api_key = api_key or os.environ.get("CODEX_API_KEY", "")
        self.max_tokens = max_tokens
        self._active_worktrees: list[WorktreeContext] = []

    # ═══════════════════════════════════════════════════
    # Worktree 管理
    # ═══════════════════════════════════════════════════

    def create_worktree(self, suffix: str = "") -> WorktreeContext:
        """创建一个隔离的 git worktree。

        原理:
        - git worktree add 创建一个新的工作目录
        - 共享 .git/objects → 不复制历史，秒级创建
        - 每个 worktree 有自己的 index + HEAD
        - 完成后 checkout 回原分支，删除 worktree

        Args:
            suffix: worktree 分支名后缀 (用于标识)

        Returns:
            WorktreeContext — 包含路径和元信息
        """
        # 确保在 repo 中
        if not (self.project_root / ".git").exists():
            raise RuntimeError(f"{self.project_root} is not a git repository")

        # 获取当前 commit
        base = subprocess.run(
            ["git", "-C", str(self.project_root), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip()[:8]

        # 生成唯一的 worktree 路径和分支名
        uid = uuid.uuid4().hex[:8]
        branch = f"worktree/{suffix}-{uid}" if suffix else f"worktree/agent-{uid}"
        wt_path = self.project_root.parent / f".worktrees/{uid}"

        # 创建 worktree
        try:
            subprocess.run(
                ["git", "-C", str(self.project_root), "worktree", "add",
                 "--detach", str(wt_path), "HEAD"],
                check=True, capture_output=True, text=True,
            )
            # 在 worktree 中创建分支
            subprocess.run(
                ["git", "-C", str(wt_path), "checkout", "-b", branch],
                check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to create worktree: {e.stderr}")

        ctx = WorktreeContext(
            worktree_path=wt_path,
            branch_name=branch,
            base_commit=base,
        )
        self._active_worktrees.append(ctx)
        return ctx

    def cleanup_worktree(self, ctx: WorktreeContext, keep_changes: bool = False) -> None:
        """清理 worktree。

        Args:
            ctx: 要清理的 worktree 上下文
            keep_changes: True → 合并回主分支; False → 直接丢弃
        """
        wt = ctx.worktree_path
        if not wt.exists():
            return

        merge_failed = False
        try:
            if keep_changes:

                #   force remove 丢全部改动。现在: merge 失败 → 保留 worktree + 上报冲突。
                result = subprocess.run(
                    ["git", "-C", str(self.project_root), "merge",
                     "--no-ff", ctx.branch_name, "-m",
                     f"Merge worktree changes from {ctx.branch_name}"],
                    capture_output=True, text=True, check=False,
                )
                if result.returncode != 0:
                    merge_failed = True
                    import logging
                    logging.getLogger("codex").error(
                        "worktree merge 冲突: branch=%s, stderr=%s",
                        ctx.branch_name, result.stderr[:500])
                    raise subprocess.CalledProcessError(
                        result.returncode, result.args, result.stdout, result.stderr)

            # 删除 worktree
            subprocess.run(
                ["git", "-C", str(self.project_root), "worktree", "remove",
                 "--force", str(wt)],
                capture_output=True, text=True, check=True,
            )

            # 删除分支
            subprocess.run(
                ["git", "-C", str(self.project_root), "branch", "-D", ctx.branch_name],
                capture_output=True, text=True, check=True,
            )
        except subprocess.CalledProcessError:
            if merge_failed:
                # H3: 冲突时不强制删 worktree — 保留现场供人工介入
                import logging
                logging.getLogger("codex").warning(
                    "worktree merge 冲突, 保留 worktree: %s", wt)
                return  # 不删 worktree, 不丢改动
            # 强制清理目录
            if wt.exists():
                shutil.rmtree(wt, ignore_errors=True)

        # 清理 worktree 元数据
        git_dir = self.project_root / ".git" / "worktrees"
        for wtdir in git_dir.glob("*"):
            try:
                wt_path_in_meta = (wtdir / "gitdir").read_text().strip()
                if str(wt) in wt_path_in_meta:
                    shutil.rmtree(wtdir, ignore_errors=True)
            except (OSError, FileNotFoundError):
                pass

        if ctx in self._active_worktrees:
            self._active_worktrees.remove(ctx)

    def cleanup_all(self) -> None:
        """清理所有活跃的 worktree"""
        for ctx in list(self._active_worktrees):
            self.cleanup_worktree(ctx, keep_changes=False)

    # ═══════════════════════════════════════════════════
    # 代码执行
    # ═══════════════════════════════════════════════════

    def run(
        self,
        task: str,
        worktree: bool = True,
        context: dict[str, Any] | None = None,
        files: list[str] | None = None,     # 拷贝到 worktree 的额外文件
        process_key: str = "",              # FIX-2: agent_id — CLI 进程注册供 kill
    ) -> CodexResult:
        """在隔离环境中执行编码任务。

        Args:
            task: 自然语言任务描述
            worktree: 是否使用 worktree 隔离
            context: 额外上下文 (Memory 加载结果等)
            files: 需要复制到 worktree 的文件列表 (数据/配置)

        Returns:
            CodexResult — 执行结果
        """
        start = datetime.now()

        # Step 1: 创建隔离环境
        ctx = None
        work_dir = self.project_root
        if worktree:
            try:
                ctx = self.create_worktree(suffix="codex")
                work_dir = ctx.worktree_path

                # 复制额外文件
                if files:
                    for f in files:
                        src = self.project_root / f
                        dst = work_dir / f
                        if src.exists():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, dst)
            except RuntimeError as e:
                return CodexResult(success=False, output="", error=str(e))

        # Step 2: 注入上下文 (写入 worktree 的临时文件)
        context_file = None
        if context:
            context_file = work_dir / ".codex_context.json"
            context_file.write_text(json.dumps(context, ensure_ascii=False, indent=2))

        # Step 3: 调用 Codex CLI
        # 异常 → fail 结果，不传播（保护 parallel_run：一个 worker 失败不挂全部）
        try:
            result = self._call_codex(task, work_dir, context_file, process_key=process_key)
        except Exception as e:
            result = CodexResult(success=False, output="", error=f"Codex call failed: {e}")
        finally:
            # Step 4: 收集变更
            files_changed = self._get_changed_files(work_dir, ctx)

            # Step 5: 清理
            if ctx:
                self.cleanup_worktree(ctx, keep_changes=result.success)

        duration = (datetime.now() - start).total_seconds()
        result.duration_s = duration
        result.files_changed = files_changed
        result.worktree_path = str(work_dir) if worktree else None
        return result

    def _call_codex(
        self,
        task: str,
        work_dir: Path,
        context_file: Path | None = None,
        process_key: str = "",
    ) -> CodexResult:
        """调用 Codex CLI SDK 执行任务。

        实际部署: 使用 openai_codex_sdk 的 Codex → start_thread → thread.run → final_response
        兼容: SDK 失败 (未认证/SDK 不可用) 时 fallback 到 subprocess 调用 codex CLI
        FIX-2 (2026-08-05): process_key = agent_id, 供 CLI 路径注册 Popen 可被 kill。
        """
        # 优先: Python SDK
        try:
            return self._call_codex_sdk(task, work_dir, context_file)
        except Exception:
            # Fallback: CLI
            return self._call_codex_cli(task, work_dir, context_file, process_key=process_key)

    @staticmethod
    def _find_codex_executable() -> str | None:
        """自动探测本机 Codex CLI 二进制路径。

        SDK 的 find_codex_path() 只查 包内 vendor + PATH，覆盖不了常见安装。
        探测顺序:
          1. 环境变量 CODEX_EXE / CODEX_PATH
          2. %LOCALAPPDATA%\\OpenAI\\Codex\\bin\\<hash>\\codex.exe (OpenAI 桌面版)
             — 取 mtime 最新的版本目录
          3. 探测不到 → 返回 None (交给 SDK 自己的 vendor/PATH 兜底)
        """
        for var in ("CODEX_EXE", "CODEX_PATH"):
            exe = os.environ.get(var)
            if exe and os.path.exists(exe):
                return exe

        local = os.environ.get("LOCALAPPDATA")
        if local:
            try:
                bin_root = Path(local) / "OpenAI" / "Codex" / "bin"
                candidates = sorted(
                    bin_root.glob("*/codex.exe"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if candidates:
                    return str(candidates[0])
            except OSError:
                pass
        return None

    def _call_codex_sdk(
        self,
        task: str,
        work_dir: Path,
        context_file: Path | None = None,
    ) -> CodexResult:
        """通过 openai_codex_sdk 调用 — 真实 API 形态。

        源码级确认 (openai_codex_sdk v0.1.11):
            client = Codex(options={...})                  # 不是 codex.Client()
            thread = client.start_thread(ThreadOptions{...})  # not client.run()
            turn = await thread.run({"type": "text", "text": ...})  # async!
            turn.final_response

        ⚠️ 认证: CLI 自己处理。常见环境 (cc-switch 指向 DeepSeek / OpenAI 桌面版):
          - config.toml 的 [model_providers] 决定 provider + base_url
          - auth.json 存凭据
          - 因此默认不传 api_key → 不设 CODEX_API_KEY → 不覆盖 auth.json。
            仅当显式提供 api_key (或 CODEX_API_KEY 环境变量) 时才传给 CLI。
        """
        import asyncio

        import openai_codex_sdk as codex

        # 构建 prompt
        prompt_parts = [task]
        if context_file and context_file.exists():
            ctx_text = context_file.read_text(encoding="utf-8")
            prompt_parts.insert(0, f"<project-context>\n{ctx_text}\n</project-context>\n")

        full_prompt = "\n".join(prompt_parts)

        # 1) Codex 实例 — 认证由 CLI 自己处理 (见下注)
        options: dict[str, Any] = {}
        codex_exe = self._find_codex_executable()
        if codex_exe:
            options["codex_path_override"] = codex_exe
        if self.api_key:
            options["api_key"] = self.api_key
        if os.environ.get("CODEX_BASE_URL"):
            options["base_url"] = os.environ["CODEX_BASE_URL"]
        client = codex.Codex(options=options)

        # 2) 启动 thread — work_dir 作为代码写入目录
        thread = client.start_thread({
            "model": self.model,
            "working_directory": str(work_dir),
            # 无人值守 agent 场景: 工作区可写, 不弹交互审批
            "sandbox_mode": "workspace-write",
            "approval_policy": "never",
            "skip_git_repo_check": True,
        })

        # 3) 运行 (async) → Turn.final_response
        #    Input 是 list 形式: [{"type": "text", "text": ...}] (normalize_input 遍历)
        turn = asyncio.run(
            thread.run([{"type": "text", "text": full_prompt}])
        )

        # 42 P5-10: 尽力捕获 token 用量 (SDK Turn.usage, 不同版本字段名不同)
        usage: dict[str, Any] = {}
        try:
            u = getattr(turn, "usage", None) or {}
            if isinstance(u, dict):
                usage = {k: v for k, v in u.items()
                         if isinstance(v, (int, float, str))}
            else:
                to_dict = getattr(u, "to_dict", None)
                if callable(to_dict):
                    usage = to_dict() or {}
        except Exception:
            usage = {}

        return CodexResult(
            success=True,
            output=turn.final_response,
            model=self.model,
            usage=usage,
        )

    def _call_codex_cli(
        self,
        task: str,
        work_dir: Path,
        context_file: Path | None = None,
        process_key: str = "",
    ) -> CodexResult:
        """通过 CLI subprocess 调用 (fallback)。


        改用 Popen + communicate + 模块级进程注册 (process_key) → kill_process() 可 Popen.kill。
        """

        #   %LOCALAPPDATA%\OpenAI\Codex\bin\<hash>\）→ 裸 "codex" 抛 FileNotFoundError。
        #   SDK 路径已用 _find_codex_executable() 探测（287 行），CLI fallback 也复用同一探测。
        codex_exe = self._find_codex_executable()

        #   `run` 子命令删除 → 改 `exec`; `--max-tokens` 无对应参数 (删除);
        #   `-C/--cd` 指定工作目录; `-o/--output-last-message` 把最终回复写文件
        #   (stdout 是 JSONL 事件流, 不便直接当结果); 无 `--api-key` 选项
        #   (认证走 CODEX_HOME/config.toml, 项目已由 cc-switch 配置指向 DeepSeek);
        #   `--dangerously-bypass-approvals-and-sandbox` 无人值守自动执行
        #   (任务在隔离 worktree, 外部已有 CMD_SAFE 边界)。
        # P3-13 (2026-08-06): 仅 pid 后缀在同一 workdir 并发两次 (worktree=False 共享
        #   目录) 会竞态覆盖 out_file → 加随机后缀。
        out_file = work_dir / f".codex_last_{os.getpid()}_{uuid.uuid4().hex[:8]}.md"
        cmd = [
            codex_exe or "codex", "exec",
            "-m", self.model,
            "-C", str(work_dir),
            "--dangerously-bypass-approvals-and-sandbox",
            "-o", str(out_file),
        ]

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(work_dir),
            )
            if process_key:
                _register_process(process_key, proc)
            try:
                out, err = proc.communicate(input=task, timeout=600)  # 10 分钟超时
            finally:
                _unregister_process(process_key)
            output = ""
            if out_file.exists():
                try:
                    output = out_file.read_text(encoding="utf-8", errors="replace")
                finally:
                    try:
                        out_file.unlink(missing_ok=True)
                    except OSError:
                        pass
            return CodexResult(
                success=proc.returncode == 0 and bool(output),
                output=output or out,
                error=err if proc.returncode != 0 else "",
                model=self.model,
            )
        except subprocess.TimeoutExpired:
            _kill_process(process_key)
            try:
                proc.kill()
            except Exception:
                pass
            return CodexResult(
                success=False, output="",
                error="Codex CLI timed out (600s)", model=self.model,
            )
        except FileNotFoundError:
            return CodexResult(
                success=False, output="",
                error="codex CLI not found — install via: pip install openai-codex-sdk",
                model=self.model,
            )

    # ═══════════════════════════════════════════════════
    # 变更追踪
    # ═══════════════════════════════════════════════════

    def _get_changed_files(
        self,
        work_dir: Path,
        ctx: WorktreeContext | None = None,
    ) -> list[str]:
        """获取 worktree 中变更的文件列表"""
        try:
            if ctx:
                # 对比 base commit 与 working tree（含未提交改动）
                # ⚠️ 不能加 HEAD：worktree 里 agent 改动通常未提交，
                #   `git diff base HEAD` 只显示已提交变更 → files_changed 恒空
                result = subprocess.run(
                    ["git", "-C", str(work_dir), "diff", "--name-only",
                     ctx.base_commit],
                    capture_output=True, text=True,
                )
            else:
                result = subprocess.run(
                    ["git", "-C", str(work_dir), "diff", "--name-only"],
                    capture_output=True, text=True,
                )
            return [f for f in result.stdout.strip().split("\n") if f]
        except Exception:
            return []

    # ═══════════════════════════════════════════════════
    # 多 Worker 并发
    # ═══════════════════════════════════════════════════

    @staticmethod
    def parallel_run(
        tasks: list[dict],
        project_root: str | Path = ".",
        max_workers: int = 4,
    ) -> list[CodexResult]:
        """并发执行多个编码任务，每个在自己的 worktree 中。

        Args:
            tasks: [{"task": "...", "model": "deepseek-flash"}, ...]
            project_root: 项目根目录
            max_workers: 最大并发数

        Returns:
            按输入顺序的 CodexResult 列表
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results: list[CodexResult | None] = [None] * len(tasks)

        def _run_one(idx: int, spec: dict) -> tuple[int, CodexResult]:
            worker = CodexWorker(
                project_root=project_root,
                model=spec.get("model", "deepseek-flash"),
            )
            result = worker.run(
                task=spec["task"],
                worktree=True,  # 强制隔离（并发安全）
                context=spec.get("context"),
            )
            worker.cleanup_all()
            return idx, result

        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as executor:
            futures = {
                executor.submit(_run_one, i, spec): i
                for i, spec in enumerate(tasks)
            }
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        return [r for r in results if r is not None]
