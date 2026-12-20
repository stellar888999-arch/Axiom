"""
Tool Layer — 统一工具接口 (ToolSpec 驱动)

T1: BaseTool 升级为 ToolSpec 模板方法模式
- validate → resolve provider → _execute → structure output → record metadata
- 每个工具必须声明 ToolSpec 契约

C2: ToolRegistry 扩展 — 确定性排序 + 权限过滤 + 能力发现
"""

from __future__ import annotations

import time
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .tool_spec import ToolSpec, ToolResult, ToolCategory, ToolCapability


# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
# 威胁: agent 工具层 (file_read/file_tree 等) 无路径限制 → 可读
#   state/agent_tokens.json (全部 agent token) / .env (API key) /
#   providers.json (provider 密钥) → 冒充 main 提权。sandbox 引入前
#   先用路径黑名单切断这条链 (纵深防御第一层; sandbox 是第二层)。
# 注意: 黑名单按**规范化绝对路径**匹配, 防相对路径/`..`/symlink 绕过。
#   已知剩余面: python/shell 工具仍可绕过 (留给 sandbox 物理隔离)。

_SENSITIVE_FILE_NAMES = {
    "agent_tokens.json",      # per-agent token (全部凭据)
    "agent_token.txt",        # 旧系统 token
    "agent_tokens.json.lock",
    "providers.json",         # provider 密钥配置
    "providers.json.lock",
    "agent_models.json",      # 模型/provider 绑定配置
    "agent_models.json.lock",
    ".env",                   # DEEPSEEK_API_KEY / MIMO_API_KEY 等
    ".env.local",
}

# 敏感目录名 (整目录不可遍历/不可读)
_SENSITIVE_DIR_NAMES = {"state", ".git", ".hg", ".svn"}


def is_sensitive_path(path: str) -> bool:
    """判断文件路径是否命中敏感黑名单 (规范化后匹配, 防绕过)。

    state/ 目录整体敏感 (agent_tokens.json / providers.json / .env 全在
    state 或项目根)。但 state/ 下也有 agent 可读的东西吗? 目前 agent 不应
    读 state/ 任何内容 (运行时内部数据), 整目录禁掉最安全。
    例外: 测试/诊断脚本在项目根跑, 不影响。
    """
    if not path:
        return False
    try:
        from pathlib import Path as _P
        resolved = _P(path).expanduser().resolve()
    except OSError:
        return False
    parts = resolved.parts
    # 任意路径段命中敏感目录 (state/.git 等) → 禁
    for p in parts:
        if p in _SENSITIVE_DIR_NAMES:
            return True
    # 文件名命中黑名单 → 禁 (含项目根 .env)
    if resolved.name in _SENSITIVE_FILE_NAMES:
        return True
    return False


def guard_sensitive(path: str, tool_name: str = "工具") -> ToolResult | None:
    """敏感路径守卫 — 命中返回失败 ToolResult, 未命中返回 None (继续执行)。

    统一入口: file_read / file_tree / 其他文件类工具 execute 开头调用。
    """
    if is_sensitive_path(path):
        return ToolResult.fail(
            f"[安全] {tool_name}: 路径被黑名单拦截 (凭据/内部数据, 禁止读取): {path}"
        )
    return None


# ═══════════════════════════════════════════════════════════════
# BaseTool — ToolSpec 驱动的模板方法
# ═══════════════════════════════════════════════════════════════

class BaseTool(ABC):
    """工具基类 — ToolSpec 驱动。

    子类必须:
    1. 定义 `spec: ToolSpec` 类属性
    2. 实现 `_execute(**kwargs) -> Any` 方法

    基类负责:
    - 参数校验 (按 input_schema)
    - Provider 解析 (按 spec.provider)
    - 超时控制 + 重试
    - 结构化输出包装 + metadata 记录
    """

    name: str = "base"
    description: str = ""
    spec: ToolSpec | None = None  # 子类覆盖此字段

    def execute(self, **kwargs) -> ToolResult:
        """模板方法: 统一执行流程。

        1. 参数校验
        2. 解析 Provider (T2 挂载点)
        3. 执行 _run()
        4. 包装结构化输出 + metadata
        """
        start = time.time()

        if not self.validate_args(**kwargs):
            return ToolResult.fail(
                f"Argument validation failed for {self.name}",
                latency_ms=0,
                provider=self.spec.provider if self.spec else "",
            )

        try:
            raw_output = self._run(**kwargs)
            elapsed = int((time.time() - start) * 1000)
            # 工具可直接返回完整 ToolResult (精确控制成功/失败/审批)
            if isinstance(raw_output, ToolResult):
                if not raw_output.metadata.get("latency_ms"):
                    raw_output.metadata["latency_ms"] = elapsed
                if not raw_output.metadata.get("provider"):
                    raw_output.metadata["provider"] = self.spec.provider if self.spec else ""
                return raw_output
            return ToolResult.ok(
                raw_output,
                latency_ms=elapsed,
                provider=self.spec.provider if self.spec else "",
                cost_tier=self.spec.cost_tier if self.spec else "free",
            )
        except Exception as e:
            elapsed = int((time.time() - start) * 1000)
            return ToolResult.fail(
                str(e),
                latency_ms=elapsed,
                provider=self.spec.provider if self.spec else "",
                cost_tier=self.spec.cost_tier if self.spec else "free",
            )

    # ═══════════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════════

    def _approval_signature(self, **kwargs) -> str:
        """调用参数签名 — 确定性生成，用于审批重放校验。

        批准后的重放: 同一 (工具, 参数) 必须匹配同一 token。
        """
        import hashlib
        import json

        clean = {
            k: v for k, v in kwargs.items()
            if k != "_approval_token" and v is not None
        }
        payload = json.dumps(clean, sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _approval_result(self, kwargs: dict, reason: str) -> ToolResult:
        """危险操作 → 拒绝执行 + 标记需审批 (返回 approval_token 供人工桥批准后重放)。"""
        return ToolResult(
            success=False,
            error=f"需审批: {reason}",
            metadata={
                **ToolResult._default_meta(),
                "requires_approval": True,
                "approval_reason": reason,
                "approval_token": self._approval_signature(**kwargs),
            },
        )

    def _approved(self, kwargs: dict) -> bool:
        """是否已带有效的审批 token 重放。"""
        token = kwargs.get("_approval_token")
        return bool(token) and token == self._approval_signature(**kwargs)

    def _run(self, **kwargs) -> Any:
        """子类实现具体逻辑。返回原始值 → 基类包装为 ToolResult。

        兼容旧代码: 如果子类覆盖了 execute()，优先用 execute()。
        """
        raise NotImplementedError(f"{self.name}._run() not implemented")

    def validate_args(self, **kwargs) -> bool:
        """参数校验 — 按 spec.input_schema 校验。

        子类可覆盖添加业务规则校验。
        """
        if self.spec and self.spec.input_schema.get("properties"):
            required = self.spec.input_schema.get("required", [])
            for key in required:
                if key not in kwargs:
                    return False
        return True

    @property
    def capability(self) -> str:
        return self.spec.capability if self.spec else ""

    @property
    def category(self) -> str:
        return self.spec.category if self.spec else ""

    @property
    def cost_tier(self) -> str:
        return self.spec.cost_tier if self.spec else "free"

    @property
    def is_idempotent(self) -> bool:
        return self.spec.idempotent if self.spec else True


# ── Git ───────────────────────────────────────────────────


class GitTool(BaseTool):
    name = "git"
    description = "Git 版本控制操作"
    spec = ToolSpec(
        name="git",
        description="Git 版本控制操作: status, log, diff, show, branch, add, commit, "
                    "push, pull, fetch, remote, tag, stash (只读 + 安全写操作)",
        capability=ToolCapability.VERSION_CONTROL,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Git command (e.g. status, diff, log)"},
                "path": {"type": "string", "description": "Repo path", "default": "."},
            },
            "required": ["command"],
        },
        permissions=("write",),
    )

    def _run(self, **kwargs) -> ToolResult:
        import shlex

        from .safe_exec import (
            GIT_ALLOWLIST, GIT_FORBIDDEN_FLAGS, check_git_command, run_safe,
        )

        command = kwargs.get("command", "status")
        repo_path = kwargs.get("path", ".")


        err = check_git_command(
            command, allowlist=GIT_ALLOWLIST, forbidden=GIT_FORBIDDEN_FLAGS,
        )
        if err:
            if self._approved(kwargs):
                pass  # 人工已批准，放行 (技术边界 run_safe 仍生效)
            else:
                return self._approval_result(kwargs, err)

        # shlex.split 保留引号内空格（command.split() 会拆坏 git commit -m "msg"）
        args = ["git", "-C", repo_path] + shlex.split(command)
        r = run_safe(args, timeout=30, allowlist=frozenset({"git"}))
        if r.error:
            return ToolResult.fail(r.error)
        return ToolResult(
            success=r.returncode == 0,
            output=r.stdout or r.stderr,
            error=r.stderr if r.returncode != 0 else None,
            metadata={**ToolResult._default_meta(),
                      "sha256": r.sha256, "command": " ".join(args)},
        )


# ── Shell ─────────────────────────────────────────────────


class ShellTool(BaseTool):
    name = "shell"
    description = "Shell 命令执行"
    spec = ToolSpec(
        name="shell",
        description="Execute whitelisted shell commands. Use for: file ops, process inspection, "
                    "package installs (pip). Only whitelisted executables; no interpreters.",
        capability=ToolCapability.SHELL_EXEC,
        category=ToolCategory.EXECUTION,
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 60},
                "cwd": {"type": "string", "description": "Working directory"},
            },
            "required": ["command"],
        },
        timeout_s=120,
        permissions=("execute",),
        cost_tier="local",
    )

    def _run(self, **kwargs) -> ToolResult:
        import shlex

        from .safe_exec import SHELL_ALLOWLIST, check_shell_command, run_safe

        command = kwargs.get("command", "echo ok")
        timeout = kwargs.get("timeout", 60)
        cwd = kwargs.get("cwd")


        err = check_shell_command(command, allowlist=SHELL_ALLOWLIST)
        if err:
            if self._approved(kwargs):
                pass  # 人工已批准，放行 (run_safe 技术边界仍生效)
            else:
                return self._approval_result(kwargs, err)

        # shell=False 恒真 → shell 元字符失去语义，无注入面
        args = shlex.split(command)
        r = run_safe(args, timeout=timeout, cwd=cwd, allowlist=SHELL_ALLOWLIST)
        if r.error:
            return ToolResult.fail(r.error)
        return ToolResult(
            success=r.returncode == 0,
            output=r.stdout,
            error=r.stderr if r.returncode != 0 else None,
            metadata={**ToolResult._default_meta(), "sha256": r.sha256},
        )


# ── Python ────────────────────────────────────────────────


class PythonTool(BaseTool):
    name = "python"
    description = "Python 脚本执行"
    spec = ToolSpec(
        name="python",
        description="Execute Python scripts. Use for: data processing, ML training scripts, "
                    "analysis. Script is written to temp file and executed. Returns stdout/stderr.",
        capability=ToolCapability.PYTHON_EXEC,
        category=ToolCategory.EXECUTION,
        input_schema={
            "type": "object",
            "properties": {
                "script": {"type": "string", "description": "Python source code to execute"},
                "args": {"type": "array", "items": {"type": "string"}, "description": "CLI args"},
                "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 300},
                "workdir": {"type": "string", "description": "Working directory (must be within project)", "default": "."},
            },
            "required": ["script"],
        },
        timeout_s=600,
        permissions=("execute", "write"),
        cost_tier="local",
    )

    def _run(self, **kwargs) -> ToolResult:
        import tempfile

        from .safe_exec import python_command, run_safe, scan_python_script, script_sha256

        script = kwargs.get("script", "")
        args = kwargs.get("args", [])
        timeout = kwargs.get("timeout", 300)
        workdir = kwargs.get("workdir")

        if not script:
            return ToolResult(success=False, output="", error="No script provided")

        # ── 危险模式扫描: os.system/rmtree/网络外传/越界路径 → 需审批 ──
        reason = scan_python_script(script, workdir=workdir)
        if reason:
            if self._approved(kwargs):
                pass  # 人工已批准，放行
            else:
                return self._approval_result(kwargs, reason)

        sha = script_sha256(script)

        # 内联脚本: 写入临时文件执行 (cwd=workdir 控制工作目录边界)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(script)
            tmp_path = f.name
        try:
            r = run_safe(
                [python_command(), tmp_path] + list(args),
                timeout=timeout, cwd=workdir,
                allowlist=frozenset({"python", "python3", "py"}),
            )
            if r.error:
                return ToolResult.fail(r.error)
            return ToolResult(
                success=r.returncode == 0,
                output=r.stdout,
                error=r.stderr if r.returncode != 0 else None,
                metadata={**ToolResult._default_meta(), "script_sha256": sha},
            )
        finally:
            import os
            os.unlink(tmp_path)


# ── ROS2 ──────────────────────────────────────────────────


class Ros2Tool(BaseTool):
    name = "ros2"
    description = "ROS2 机器人中间件操作"
    spec = ToolSpec(
        name="ros2",
        description="ROS2 robot middleware operations: topic pub/sub, service call, "
                    "node lifecycle, bag record/play.",
        capability=ToolCapability.ROS2,
        category=ToolCategory.EMBODIED,
        permissions=("execute", "network"),
        cost_tier="local",
        timeout_s=30,
        parallel_ok=False,
    )

    def execute(self, **kwargs) -> ToolResult:
        from .safe_exec import run_safe
        # 38 A1: 真实 ros2 CLI (CMD_SAFE 白名单)
        op = kwargs.get("op", "node list")
        args = ["ros2"] + (op.split() if isinstance(op, str) else list(op))
        r = run_safe(args, timeout=self.spec.timeout_s, allowlist=frozenset({"ros2"}))
        if r.error:
            return ToolResult.fail(r.error, provider="ros2")
        return ToolResult.ok(r.stdout.strip() or f"ros2 {op} 完成", provider="ros2")


class IsaacSimTool(BaseTool):
    name = "isaac_sim"
    description = "NVIDIA Isaac Sim 仿真环境操作"
    spec = ToolSpec(
        name="isaac_sim",
        description="NVIDIA Isaac Sim simulation: load scene, spawn objects, "
                    "run physics, capture sensor data.",
        capability=ToolCapability.ISAAC_SIM,
        category=ToolCategory.EMBODIED,
        permissions=("execute",),
        cost_tier="local",
        timeout_s=120,
        parallel_ok=False,
    )

    def execute(self, **kwargs) -> ToolResult:
        from .safe_exec import python_command, run_safe
        # 38 A1: 真实 Isaac Sim 启动 (python -m isaacsim, CMD_SAFE)
        action = kwargs.get("action", "headless_run")
        script = kwargs.get("script", "")
        cmd = [python_command(), "-m", "isaacsim", "headless" if action == "headless_run" else "run"]
        if script:
            cmd = [python_command(), "-m", "isaacsim", "run", script]
        r = run_safe(cmd, timeout=self.spec.timeout_s, allowlist=frozenset({"python", "python3"}))
        if r.error:
            return ToolResult.fail(r.error, provider="isaac_sim")
        return ToolResult.ok(r.stdout.strip() or f"isaac sim {action} 完成", provider="isaac_sim")


class WandBTool(BaseTool):
    name = "wandb"
    description = "Weights & Biases 实验追踪"
    spec = ToolSpec(
        name="wandb",
        description="WandB experiment tracking: log metrics, artifacts, hyperparameters. "
                    "Query runs, download artifacts, compare experiments.",
        capability=ToolCapability.EXPERIMENT_TRACK,
        category=ToolCategory.EXPERIMENT,
        permissions=("network",),
        cost_tier="api_cheap",
        timeout_s=30,
        provider="wandb",
    )

    def execute(self, **kwargs) -> ToolResult:
        import os
        # 38 A1: 真实 wandb 查询 (库+key 就绪才执行)
        try:
            import wandb  # noqa: F401
        except ImportError:
            return ToolResult.fail("wandb 库未安装 (pip install wandb)", provider="wandb")
        if not os.environ.get("WANDB_API_KEY"):
            return ToolResult.fail("WANDB_API_KEY 未配置 (providers.yaml wandb.api_key_env)",
                                   provider="wandb")
        project = kwargs.get("project", "")
        if not project:
            return ToolResult.fail("project 必填 (entity/project)", provider="wandb")
        try:
            api = wandb.Api()
            runs = api.runs(project, order="-created_at")
            top = [{"name": r.name, "state": r.state, "summary": dict(r.summary)}
                   for r in list(runs)[: int(kwargs.get("limit", 5))]]
            return ToolResult.ok({"project": project, "count": len(top), "runs": top},
                                 provider="wandb")
        except Exception as e:
            return ToolResult.fail(f"wandb API 调用失败: {e}", provider="wandb")


class PaperTool(BaseTool):
    name = "paper"
    description = "论文搜索与下载 (ArXiv / Semantic Scholar)"
    spec = ToolSpec(
        name="paper",
        description="Search academic papers via ArXiv and Semantic Scholar APIs. "
                    "Returns paper metadata: title, authors, abstract, PDF URL, year, citations.",
        capability=ToolCapability.PAPER_SEARCH,
        category=ToolCategory.PAPER,
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Max papers to return", "default": 10},
                "source": {"type": "string", "enum": ["arxiv", "semantic_scholar", "both"], "default": "both"},
            },
            "required": ["query"],
        },
        permissions=("network",),
        cost_tier="api_cheap",
        timeout_s=30,
        provider="arxiv",
    )

    def execute(self, **kwargs) -> ToolResult:
        from .impl import paper_search
        query = kwargs.get("query", "")
        if not query:
            return ToolResult.fail("query 必填")
        source = kwargs.get("source", "both")
        try:
            max_results = int(kwargs.get("max_results", 10))
        except (TypeError, ValueError):
            max_results = 10
        papers = paper_search(query, source=source, max_results=max_results)
        if not papers:
            return ToolResult.fail("搜索无结果或 API 不可达", provider="arxiv")
        return ToolResult.ok({"query": query, "count": len(papers), "papers": papers},
                             provider="arxiv")


# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════

# ── C 代码&仓库: file_read / file_write / code_search ──


class FileReadTool(BaseTool):
    name = "file_read"
    description = "Read file contents"
    spec = ToolSpec(
        name="file_read",
        description="Read file contents. Supports text files, source code, configs. "
                    "Returns file content with line numbers.",
        capability=ToolCapability.FILE_READ,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read"},
                "offset": {"type": "integer", "description": "Start line (0-indexed)"},
                "limit": {"type": "integer", "description": "Max lines to read"},
            },
            "required": ["path"],
        },
        permissions=("readonly",),
        output_type="text",
    )

    def execute(self, **kwargs) -> ToolResult:
        import os
        path = kwargs.get("path", "")

        blocked = guard_sensitive(path, "file_read")
        if blocked is not None:
            return blocked
        try:
            if not os.path.exists(path):
                return ToolResult.fail(f"File not found: {path}")
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            offset = kwargs.get("offset", 0)
            limit = kwargs.get("limit", len(lines))
            selected = lines[offset:offset + limit]
            numbered = "".join(f"{i+offset+1:4d}|{l}" for i, l in enumerate(selected))
            return ToolResult.ok(numbered)
        except Exception as e:
            return ToolResult.fail(str(e))


class FileTreeTool(BaseTool):
    name = "file_tree"
    description = "List directory contents"
    spec = ToolSpec(
        name="file_tree",
        description="List directory contents (recursive, depth-limited). Returns "
                    "relative paths with type markers (dir/file). Read-only.",
        capability=ToolCapability.FILE_TREE,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to list", "default": "."},
                "depth": {"type": "integer", "description": "Max recursion depth (default 2)", "default": 2},
                "limit": {"type": "integer", "description": "Max entries returned (default 200)", "default": 200},
            },
            "required": [],
        },
        permissions=("readonly",),
        output_type="text",
    )

    def execute(self, **kwargs) -> ToolResult:
        import os

        root = kwargs.get("path", ".")
        depth = int(kwargs.get("depth", 2) or 2)
        limit = int(kwargs.get("limit", 200) or 200)

        blocked = guard_sensitive(root, "file_tree")
        if blocked is not None:
            return blocked
        if not os.path.isdir(root):
            return ToolResult.fail(f"目录不存在: {root}")
        try:
            entries: list[str] = []


            #   全部文件 (COMMIT_EDITMSG/HEAD/objects...) → 输出 5KB+ 无用 token 喂 LLM
            #   → 上下文膨胀 + 后续轮次变慢 (用户反馈"回应太慢")。
            _NOISE_DIRS = {
                ".git", ".hg", ".svn", "node_modules", "__pycache__",
                ".venv", "venv", ".claude", ".turbo", ".next", "dist",
            }

            def walk(cur: str, rel: str, d: int) -> None:
                if d < 0 or len(entries) >= limit:
                    return
                try:
                    names = sorted(os.listdir(cur))
                except OSError as exc:
                    entries.append(f"{rel}/ [error: {exc}]")
                    return
                for n in names:
                    if len(entries) >= limit:
                        break

                    if is_sensitive_path(os.path.join(cur, n)):
                        continue
                    full = os.path.join(cur, n)
                    child = os.path.join(rel, n) if rel else n
                    if os.path.isdir(full):
                        if n in _NOISE_DIRS:
                            entries.append(f"{child}/ [skipped]")
                            continue
                        entries.append(f"{child}/")
                        walk(full, child, d - 1)
                    else:
                        entries.append(child)

            walk(root, "", depth)
            return ToolResult.ok("\n".join(entries) or "(空目录)")
        except Exception as exc:
            return ToolResult.fail(str(exc))


class VisualAnalyzeTool(BaseTool):
    """ 2026-08-08 (用户反馈"图片输入相当于无输入"): 图片 → MiMo 视觉描述。

    复用 api_server.visual_analyze_image (MIMO_API_KEY, 安全校验, 下采样)。
    _format_inputs 现在列出附件 → LLM 主动调本工具看图 → 内容进上下文。
    """
    name = "visual_analyze"
    description = "Analyze an image and return its content description"
    spec = ToolSpec(
        name="visual_analyze",
        description="Analyze an image and return its content description.",
        capability=ToolCapability.VISUAL_ANALYZE,
        category=ToolCategory.PERCEPTION,
        input_schema={
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "图片文件路径"},
                "prompt": {"type": "string", "description": "分析提示, 可选"},
            },
            "required": ["image_path"],
        },
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> ToolResult:
        from src.server.api_server import visual_analyze_image
        result = visual_analyze_image(
            str(kwargs.get("image_path", "")),
            str(kwargs.get("prompt", "")),
        )
        if isinstance(result, dict) and result.get("error"):
            return ToolResult.fail(str(result["error"]))
        desc = result.get("description") if isinstance(result, dict) else None
        return ToolResult.ok(desc or str(result))


class FileWriteTool(BaseTool):
    name = "file_write"
    description = "Write or modify file contents"
    spec = ToolSpec(
        name="file_write",
        description="Write content to a file. Creates parent directories if needed. "
                    "Use for: creating new files, overwriting existing files, writing configs.",
        capability=ToolCapability.FILE_WRITE,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write"},
                "content": {"type": "string", "description": "Content to write"},
                "mode": {"type": "string", "enum": ["w", "a"], "default": "w"},
            },
            "required": ["path", "content"],
        },
        permissions=("write",),
        idempotent=True,
    )

    def execute(self, **kwargs) -> ToolResult:
        import os
        path = kwargs.get("path", "")
        content = kwargs.get("content", "")
        mode = kwargs.get("mode", "w")
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, mode, encoding="utf-8") as f:
                f.write(content)
            return ToolResult.ok(f"Wrote {len(content)} chars to {path}")
        except Exception as e:
            return ToolResult.fail(str(e))


class CodeSearchTool(BaseTool):
    name = "code_search"
    description = "Search codebase with regex patterns"
    spec = ToolSpec(
        name="code_search",
        description="Search code using regex patterns. Returns file:line:match. "
                    "Supports file type glob filtering.",
        capability=ToolCapability.CODE_SEARCH,
        category=ToolCategory.CODE,
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern to search"},
                "path": {"type": "string", "description": "Search directory", "default": "."},
                "glob": {"type": "string", "description": "File glob filter (e.g. *.py)"},
            },
            "required": ["pattern"],
        },
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> ToolResult:
        from .safe_exec import run_safe

        pattern = kwargs.get("pattern", "")
        search_path = kwargs.get("path", ".")
        glob_filter = kwargs.get("glob", "")
        cmd = ["rg", "--no-heading", "-n", pattern, search_path]
        if glob_filter:
            cmd += ["-g", glob_filter]
        r = run_safe(cmd, timeout=30, allowlist=frozenset({"rg"}))
        if r.error:
            return ToolResult.fail(r.error or "ripgrep (rg) not installed")
        output = r.stdout or r.stderr or "No matches"
        return ToolResult.ok(output[:5000])  # 限制输出长度


# ── E 执行&计算: job_launch / gpu_monitor ──


class JobLaunchTool(BaseTool):
    name = "job_launch"
    description = "Launch training/inference job (local or SLURM)"
    spec = ToolSpec(
        name="job_launch",
        description="Launch a training or inference job. Supports local execution "
                    "and SLURM submission. Returns job ID for tracking.",
        capability=ToolCapability.JOB_LAUNCH,
        category=ToolCategory.EXECUTION,
        input_schema={
            "type": "object",
            "properties": {
                "script": {"type": "string", "description": "Script to run"},
                "args": {"type": "array", "items": {"type": "string"}},
                "scheduler": {"type": "string", "enum": ["local", "slurm"], "default": "local"},
                "gpus": {"type": "integer", "description": "Number of GPUs", "default": 1},
            },
            "required": ["script"],
        },
        permissions=("execute",),
        timeout_s=3600,
        cost_tier="local",
    )

    def _run(self, **kwargs) -> ToolResult:
        from pathlib import Path

        from .safe_exec import python_command, script_sha256, scan_python_script

        script = kwargs.get("script", "")
        scheduler = kwargs.get("scheduler", "local")

        # ── 目录边界: script 必须落在项目内 (workdir 默认 ".") ──
        root = Path(kwargs.get("workdir") or ".").resolve()
        script_path = Path(script)
        if not script_path.is_absolute():
            script_path = root / script_path
        script_path = script_path.resolve()
        try:
            script_path.relative_to(root)
        except ValueError:
            return ToolResult.fail(
                f"script 越出工作目录边界: {script_path} (仅允许 {root} 内)",
            )

        script_text = script_path.read_text(encoding="utf-8", errors="replace")
        sha = script_sha256(script_text)

        # N2 (2026-08-06): 危险扫描 — 曾 subprocess.Popen 直调绕过 run_safe/scan_python_script
        #   (唯一 subprocess 出口契约); 第三次核查确认仍断。
        danger = scan_python_script(script_text, workdir=root)
        if danger:
            return ToolResult.fail(danger, script_sha256=sha)

        try:
            if scheduler == "local":
                import subprocess
                proc = subprocess.Popen(
                    [python_command(), str(script_path)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True,
                )
                return ToolResult.ok(
                    f"Job launched (pid={proc.pid})",
                    provider="local", script_sha256=sha,
                )
            else:
                from .safe_exec import run_safe
                r = run_safe(["sbatch", str(script_path)], timeout=60,
                             allowlist=frozenset({"sbatch"}))
                if r.error:
                    return ToolResult.fail(r.error, provider="slurm", script_sha256=sha)
                return ToolResult.ok(r.stdout.strip() or "SLURM submitted",
                                     provider="slurm", script_sha256=sha)
        except Exception as e:
            return ToolResult.fail(str(e))


class GpuMonitorTool(BaseTool):
    name = "gpu_monitor"
    description = "Query GPU status (nvidia-smi)"
    spec = ToolSpec(
        name="gpu_monitor",
        description="Query NVIDIA GPU status: utilization, memory, temperature, processes. "
                    "Uses nvidia-smi. Returns structured JSON.",
        capability=ToolCapability.GPU_MONITOR,
        category=ToolCategory.EXECUTION,
        permissions=("readonly",),
        output_type="structured",
        timeout_s=10,
    )

    def execute(self, **kwargs) -> ToolResult:
        from .safe_exec import run_safe

        r = run_safe(
            ["nvidia-smi",
             "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            timeout=10, allowlist=frozenset({"nvidia-smi"}),
        )
        if r.error:
            return ToolResult.ok({"gpus": [], "count": 0, "note": r.error})
        gpus = []
        for line in r.stdout.strip().split("\n"):
            if line:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    gpus.append({
                        "index": parts[0], "name": parts[1],
                        "util_pct": parts[2], "mem_used": parts[3],
                        "mem_total": parts[4], "temp_c": parts[5],
                    })
        return ToolResult.ok({"gpus": gpus, "count": len(gpus)})


# ── D 数据: dataset_inspect ──


class DatasetInspectTool(BaseTool):
    name = "dataset_inspect"
    description = "Inspect dataset structure and samples"
    spec = ToolSpec(
        name="dataset_inspect",
        description="Inspect a dataset directory or file. Shows file count, "
                    "directory structure, sample file contents.",
        capability=ToolCapability.DATASET_INSPECT,
        category=ToolCategory.DATA,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Dataset path"},
                "max_samples": {"type": "integer", "description": "Max samples to show", "default": 5},
            },
            "required": ["path"],
        },
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> ToolResult:
        import os, json
        path = kwargs.get("path", "")
        max_samples = kwargs.get("max_samples", 5)
        try:
            if not os.path.exists(path):
                return ToolResult.fail(f"Path not found: {path}")

            info = {"path": path, "type": "directory" if os.path.isdir(path) else "file"}
            if os.path.isdir(path):
                files = []
                for root, dirs, filenames in os.walk(path):
                    for fn in filenames[:max_samples]:
                        fp = os.path.join(root, fn)
                        files.append({"name": os.path.relpath(fp, path), "size": os.path.getsize(fp)})
                total = sum(1 for _ in os.walk(path) for __ in _[2])
                info["total_files"] = total
                info["samples"] = files[:max_samples]
            else:
                info["size"] = os.path.getsize(path)
            return ToolResult.ok(info)
        except Exception as e:
            return ToolResult.fail(str(e))


# ── X 实验: train / eval ──

#   file_write + python 写训练/评估代码 (安全壳等价)。原工具依赖 train.py/eval.py
#   脚本不存在 → 永远失败 (表面落地)。删工具类 + 注册, 保留 python/file_write 让
#   模型自写。数据可复现性仍由 checkpoint/data_register 覆盖。


# ── 数据可复现性 (30): data_register / checkpoint (2026-08-13 补齐) ──


def _dir_checksum(path: str, max_files: int = 500, sample_bytes: int = 4096) -> str:
    """目录/文件级 checksum (30 ): 排序文件路径 + 大小 + 内容前 N 字节聚合。

    大目录限流 (max_files + 每文件 sample_bytes) 防慢; 确定性排序保证可复现。
    """
    import hashlib
    import os
    h = hashlib.sha256()

    def _feed(f: str) -> None:
        try:
            size = os.path.getsize(f)
            with open(f, "rb") as fh:
                data = fh.read(sample_bytes)
            h.update(f.encode("utf-8", "replace"))
            h.update(str(size).encode())
            h.update(data)
        except OSError:
            h.update(b"<unreadable>")

    if os.path.isfile(path):
        _feed(path)
        return h.hexdigest()
    if not os.path.isdir(path):
        raise ValueError(f"path 不是目录/文件: {path}")
    files = [os.path.join(root, fn) for root, _, fns in os.walk(path) for fn in fns]
    files.sort()
    for f in files[:max_files]:
        _feed(f)
    h.update(f"<total:{len(files)}>".encode())
    return h.hexdigest()


class DataRegisterTool(BaseTool):
    name = "data_register"
    description = "Register a dataset version with checksum"
    spec = ToolSpec(
        name="data_register",
        description="Register a dataset directory/file as a new version. Computes a "
                    "deterministic directory checksum, appends to the dataset registry "
                    "(state/datasets.json), returns {registry_id, version, checksum}. "
                    "Old versions kept for traceability (30 ).",
        capability=ToolCapability.DATA_REGISTER,
        category=ToolCategory.DATA,
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Dataset name (e.g. demolab_cup_grasp)"},
                "path": {"type": "string", "description": "Dataset directory or file path"},
                "version": {"type": "string", "description": "Semantic version (optional; auto v+checksum8)"},
                "source": {"type": "string", "description": "acquisition/sim/mixed (optional)"},
                "parent_version": {"type": "string", "description": "derived-from version (optional)"},
            },
            "required": ["name", "path"],
        },
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> ToolResult:
        import json
        import os
        import time
        import uuid
        from datetime import datetime
        from pathlib import Path
        from src.paths import PROJECT_ROOT
        name = str(kwargs.get("name", "")).strip()
        path = str(kwargs.get("path", "")).strip()
        if not name or not path:
            return ToolResult.fail("data_register 需 name 和 path")
        if not os.path.exists(path):
            return ToolResult.fail(f"path 不存在: {path}")
        try:
            checksum = _dir_checksum(path)
        except ValueError as e:
            return ToolResult.fail(str(e))
        reg_path = PROJECT_ROOT / "state" / "datasets.json"
        # state_dir 可选覆盖 (测试注入 tmp_path, 默认 PROJECT_ROOT/state)
        if kwargs.get("state_dir"):
            reg_path = Path(str(kwargs["state_dir"])) / "datasets.json"
        entries: list[dict] = []
        if reg_path.exists():
            try:
                entries = json.loads(reg_path.read_text(encoding="utf-8")) or []
            except Exception:
                entries = []
        version = str(kwargs.get("version", "")).strip() or f"v0.{checksum[:8]}"
        entry = {
            "id": f"ds_{int(time.time())}_{uuid.uuid4().hex[:6]}",
            "name": name, "version": version, "path": path,
            "checksum": checksum,
            "source": str(kwargs.get("source", "")).strip(),
            "parent_version": str(kwargs.get("parent_version", "")).strip(),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        entries.append(entry)
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        reg_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        return ToolResult.ok({
            "registry_id": entry["id"], "version": entry["version"],
            "checksum": entry["checksum"], "name": name,
            "created_at": entry["created_at"],
        }, tool="data_register")


class CheckpointTool(BaseTool):
    name = "checkpoint"
    description = "Record or validate a training checkpoint with fingerprint"
    spec = ToolSpec(
        name="checkpoint",
        description="Record or validate a training checkpoint against the environment "
                    "fingerprint (code/config/data). On restore, warns if the fingerprint "
                    "changed — 'checkpoint may not apply' (30 ). Actions: save | restore | list.",
        capability=ToolCapability.CHECKPOINT,
        category=ToolCategory.EXPERIMENT,
        input_schema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "save | restore | list"},
                "path": {"type": "string", "description": "Checkpoint path (save/restore)"},
                "experiment_id": {"type": "string", "description": "Optional experiment id (list 过滤)"},
                "note": {"type": "string", "description": "Optional note (save)"},
            },
            "required": ["action"],
        },
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> ToolResult:
        import json
        from datetime import datetime
        from pathlib import Path
        from src.paths import PROJECT_ROOT
        action = str(kwargs.get("action", "")).strip()
        if action not in ("save", "restore", "list"):
            return ToolResult.fail("checkpoint action 需 save|restore|list")
        reg_path = PROJECT_ROOT / "state" / "checkpoints.json"
        if kwargs.get("state_dir"):
            reg_path = Path(str(kwargs["state_dir"])) / "checkpoints.json"
        entries: list[dict] = []
        if reg_path.exists():
            try:
                entries = json.loads(reg_path.read_text(encoding="utf-8")) or []
            except Exception:
                entries = []
        if action == "save":
            path = str(kwargs.get("path", "")).strip()
            if not path:
                return ToolResult.fail("checkpoint save 需 path")
            from src.repro.fingerprint import fingerprint
            fp = fingerprint()
            entry = {
                "path": path, "fingerprint": fp,
                "experiment_id": str(kwargs.get("experiment_id", "")).strip(),
                "note": str(kwargs.get("note", "")).strip(),
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            entries.append(entry)
            reg_path.parent.mkdir(parents=True, exist_ok=True)
            reg_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
            return ToolResult.ok({"ok": True, "path": path, "fingerprint": fp},
                                 tool="checkpoint")
        if action == "restore":
            path = str(kwargs.get("path", "")).strip()
            if not path:
                return ToolResult.fail("checkpoint restore 需 path")
            from src.repro.fingerprint import check_stale, fingerprint
            saved = next((e for e in entries if e.get("path") == path), None)
            if saved is None:
                return ToolResult.fail(
                    f"checkpoint 未登记: {path} (先 checkpoint save 记录指纹)")
            current = fingerprint()
            stale = check_stale(str(saved.get("fingerprint", "")))
            out = {"ok": True, "path": path, "stale": stale,
                   "saved_fp": saved.get("fingerprint"), "current_fp": current}
            if stale:
                out["warning"] = "代码/参数/数据已变，此 checkpoint 可能不适用 (30 )"
            return ToolResult.ok(out, tool="checkpoint")
        # list
        exp = str(kwargs.get("experiment_id", "")).strip()
        rows = [e for e in entries if not exp or e.get("experiment_id") == exp]
        return ToolResult.ok({"checkpoints": rows[-20:]}, tool="checkpoint")


# ── 跨项目经验迁移 (33): transfer — query / borrow (2026-08-13 补 agent 工具) ──


class TransferTool(BaseTool):
    name = "transfer"
    description = "Cross-project experience transfer"
    spec = ToolSpec(
        name="transfer",
        description="Cross-project experience transfer (33). Actions: "
                    "query — 搜索已有经验 Pattern (按关键词/领域); "
                    "borrow — 为目标项目问题从已有经验生成迁移假设 (含 baseline 强制对照)。",
        capability=ToolCapability.TRANSFER,
        category=ToolCategory.PAPER,
        input_schema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "query | borrow"},
                "query": {"type": "string", "description": "搜索关键词 (query 用, 可选)"},
                "domain": {"type": "string", "description": "领域过滤 (query 用, 可选)"},
                "problem_description": {"type": "string", "description": "目标项目遇到的问题 (borrow)"},
                "target_project": {"type": "string", "description": "目标项目名 (borrow)"},
                "target_domain": {"type": "string", "description": "目标领域 (borrow 可选)"},
                "max_candidates": {"type": "integer", "description": "最多候选 (borrow)", "default": 3},
            },
            "required": ["action"],
        },
        permissions=("readonly",),
    )

    def execute(self, **kwargs) -> ToolResult:
        action = str(kwargs.get("action", "")).strip()
        if action not in ("query", "borrow"):
            return ToolResult.fail("transfer action 需 query|borrow")
        try:
            from src.server.api_server import get_transfer_components
            store, loop = get_transfer_components()
        except Exception as e:
            return ToolResult.fail(f"transfer 后端不可用: {e}")
        if action == "query":
            q = str(kwargs.get("query", "")).strip()
            domain = str(kwargs.get("domain", "")).strip()
            try:
                if q:
                    patterns = store.query_by_text(q, limit=10)
                elif domain:
                    patterns = store.query(domain=domain, limit=10)
                else:
                    patterns = store.list_all()[:10]
            except Exception as e:
                return ToolResult.fail(f"query 失败: {e}")
            return ToolResult.ok(
                {"patterns": [p.to_dict() for p in patterns]}, tool="transfer")
        # borrow
        problem = str(kwargs.get("problem_description", "")).strip()
        target = str(kwargs.get("target_project", "")).strip()
        if not problem or not target:
            return ToolResult.fail("borrow 需 problem_description 和 target_project")
        try:
            max_c = max(1, int(kwargs.get("max_candidates", 3)))
        except (TypeError, ValueError):
            max_c = 3
        try:
            hyps = loop.borrow(
                problem_description=problem,
                target_project=target,
                target_domain=str(kwargs.get("target_domain", "")).strip(),
                max_candidates=max_c,
            )
            return ToolResult.ok(
                {"hypotheses": [h.to_dict() for h in hyps]}, tool="transfer")
        except Exception as e:
            return ToolResult.fail(f"borrow 失败: {e}")


# ── A 分析: plot / metric_summary ──


class PlotTool(BaseTool):
    name = "plot"
    description = "Generate plots from data"
    spec = ToolSpec(
        name="plot",
        description="Generate plots from data files or inline data. Supports line, scatter, "
                    "bar, histogram. Returns file path to saved PNG/SVG.",
        capability=ToolCapability.PLOT,
        category=ToolCategory.ANALYSIS,
        input_schema={
            "type": "object",
            "properties": {
                "data": {"type": "string", "description": "Path to CSV/JSON data file"},
                "x": {"type": "string", "description": "X-axis column name"},
                "y": {"type": "string", "description": "Y-axis column name"},
                "kind": {"type": "string", "enum": ["line", "scatter", "bar", "hist"], "default": "line"},
                "title": {"type": "string", "description": "Plot title"},
                "output": {"type": "string", "description": "Output file path (.png)"},
            },
            "required": ["data", "x", "y"],
        },
        permissions=("readonly", "write"),
        output_type="file",
        timeout_s=30,
        cost_tier="local",
    )

    def execute(self, **kwargs) -> ToolResult:
        from .impl import plot
        data = kwargs.get("data", "")
        x = kwargs.get("x", "")
        y = kwargs.get("y", "")
        if not data or not x or not y:
            return ToolResult.fail("data/x/y 必填")
        result = plot(data, x, y, kind=kwargs.get("kind", "line"),
                      title=kwargs.get("title", ""), output=kwargs.get("output", ""))
        if "error" in result:
            return ToolResult.fail(result["error"], provider="local")
        return ToolResult.ok(result, provider="local")


class MetricSummaryTool(BaseTool):
    name = "metric_summary"
    description = "Summarize experiment metrics"
    spec = ToolSpec(
        name="metric_summary",
        description="Summarize metrics across experiments. Computes mean/std/min/max "
                    "for each metric. Returns structured comparison table.",
        capability=ToolCapability.METRIC_SUMMARY,
        category=ToolCategory.ANALYSIS,
        input_schema={
            "type": "object",
            "properties": {
                "runs": {"type": "array", "items": {"type": "string"},
                         "description": "List of run IDs or paths to compare"},
                "metrics": {"type": "array", "items": {"type": "string"},
                            "description": "Metrics to summarize"},
            },
            "required": ["runs"],
        },
        permissions=("readonly",),
        output_type="structured",
        timeout_s=30,
    )

    def execute(self, **kwargs) -> ToolResult:
        from .impl import summarize_metrics
        runs = kwargs.get("runs", [])
        if not runs:
            return ToolResult.fail("runs 必填 (run ID 或路径列表)")
        return ToolResult.ok(summarize_metrics(runs, kwargs.get("metrics", [])))


# ── P 论文: kb_write ──


class KbWriteTool(BaseTool):
    name = "kb_write"
    description = "Write to project knowledge base"
    spec = ToolSpec(
        name="kb_write",
        description="Write an entry to the project knowledge base. "
                    "Each entry has title, content, level (0-3), and tags. "
                    "The KB is the project's long-term memory.",
        capability=ToolCapability.KB_WRITE,
        category=ToolCategory.PAPER,
        input_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Entry title"},
                "content": {"type": "string", "description": "Entry content (markdown)"},
                "level": {"type": "integer", "description": "Memory level (0-3)", "default": 2},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags"},
            },
            "required": ["title", "content"],
        },
        permissions=("write",),
        idempotent=True,
    )

    def execute(self, **kwargs) -> ToolResult:
        import json, uuid
        from datetime import datetime
        from src.paths import PROJECT_ROOT
        title = kwargs.get("title", "")
        content = kwargs.get("content", "")
        level = kwargs.get("level", 2)
        tags = kwargs.get("tags", [])
        # P3-12 (2026-08-06): 曾 CWD 相对 "knowledge_base" — 换 CWD 启动写错目录。
        kb_dir = PROJECT_ROOT / "knowledge_base"
        try:
            kb_dir.mkdir(parents=True, exist_ok=True)
            entry = {
                "id": str(uuid.uuid4())[:8],
                "title": title, "content": content,
                "level": level, "tags": tags,
                "created_at": datetime.now().isoformat(),
            }
            filename = f"kb_{entry['id']}.json"
            (kb_dir / filename).write_text(
                json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
            return ToolResult.ok(f"KB entry saved: {filename}")
        except Exception as e:
            return ToolResult.fail(str(e))


# ── S 感知: web_search / doc_read ──


class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web for current information"
    spec = ToolSpec(
        name="web_search",
        description="Search the web. Returns title, URL, and snippet for each result. "
                    "Use for: finding recent papers, documentation, news.",
        capability=ToolCapability.WEB_SEARCH,
        category=ToolCategory.PERCEPTION,
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Max results", "default": 10},
            },
            "required": ["query"],
        },
        permissions=("network",),
        cost_tier="api_cheap",
        timeout_s=30,
        provider="web_search",
    )

    def execute(self, **kwargs) -> ToolResult:
        from .impl import web_search
        query = kwargs.get("query", "")
        if not query:
            return ToolResult.fail("query 必填")
        try:
            max_results = int(kwargs.get("max_results", 5))
        except (TypeError, ValueError):
            max_results = 5
        results = web_search(query, max_results)
        if not results:
            return ToolResult.fail("搜索无结果或 API 不可达", provider="web_search")
        return ToolResult.ok({"query": query, "count": len(results), "results": results},
                             provider="web_search")


class DocReadTool(BaseTool):
    name = "doc_read"
    description = "Read and extract text from documents (PDF/DOCX/MD)"
    spec = ToolSpec(
        name="doc_read",
        description="Extract text content from documents: PDF, DOCX, Markdown, plain text. "
                    "Returns extracted text with page/section markers.",
        capability=ToolCapability.DOC_READ,
        category=ToolCategory.PERCEPTION,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Document file path"},
                "max_pages": {"type": "integer", "description": "Max pages (PDF)", "default": 20},
            },
            "required": ["path"],
        },
        permissions=("readonly",),
        output_type="text",
        timeout_s=60,
    )

    def execute(self, **kwargs) -> ToolResult:
        from .impl import pdf_to_text, docx_to_text
        path = kwargs.get("path", "")
        try:
            ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
            if ext in ("md", "txt", "py", "yaml", "json", "toml"):
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    return ToolResult.ok(f.read()[:10000])
            elif ext == "pdf":
                text = pdf_to_text(path, kwargs.get("max_pages", 20))
                if text is None:
                    return ToolResult.fail("PDF 提取需要 PyMuPDF 或 pdfplumber (未安装)")
                return ToolResult.ok(text[:10000])
            elif ext == "docx":
                text = docx_to_text(path)
                if text is None:
                    return ToolResult.fail("DOCX 提取需要 python-docx (未安装)")
                return ToolResult.ok(text[:10000])
            else:
                return ToolResult.fail(f"Unsupported format: {ext}")
        except Exception as e:
            return ToolResult.fail(str(e))


# ── Tool Registry ─────────────────────────────────────────


class ToolRegistry:
    """工具注册表 — 统一管理所有可用工具。

    C2: 输出 tool schemas 时按确定性排序（name → description → parameters），
    确保相同的工具集总是产生相同的 JSON → 相同的 hash → Prefix Cache 命中。
    """

    _tools: dict[str, BaseTool] = {}

    @classmethod
    def register(cls, tool: BaseTool) -> None:
        cls._tools[tool.name] = tool

    @classmethod
    def get(cls, name: str) -> BaseTool | None:
        return cls._tools.get(name)

    @classmethod
    def list_tools(cls) -> list[str]:
        return list(cls._tools.keys())

    @classmethod
    def execute(cls, tool_name: str, **kwargs) -> ToolResult:
        t0 = time.time()
        tool = cls._tools.get(tool_name)
        if tool is None:
            return ToolResult(success=False, output="", error=f"Unknown tool: {tool_name}")
        # T6-1 (2026-08-06 审查修): 提取 caller 身份 (api_server 注入, 不传给工具)
        caller = kwargs.pop("_caller", None)
        result = tool.execute(**kwargs)
        # T6: 工具执行审计 (JSONL atomic append)
        cls._audit(tool_name, kwargs, result, t0, caller=caller)
        return result

    @classmethod
    def _audit(cls, tool_name: str, args: dict, result: ToolResult, t0: float,
               caller: str | None = None) -> None:
        """T6: 记录工具执行审计到 state/tool_audit.jsonl (atomic append)。"""
        try:
            from pathlib import Path as _Path
            from src.paths import PROJECT_ROOT
            audit_dir = PROJECT_ROOT / "state"
            audit_dir.mkdir(parents=True, exist_ok=True)
            audit_file = audit_dir / "tool_audit.jsonl"
            # 摘要: 截断过长参数内容
            args_summary = {}
            for k, v in (args or {}).items():
                s = str(v)
                args_summary[k] = s[:200] + ("..." if len(s) > 200 else "")
            entry = json.dumps({
                "ts": time.time(),
                "tool": tool_name,
                "agent_id": caller or "",
                "args": args_summary,
                "success": result.success,
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "provider": getattr(result, "provider", None) or "",
            }, ensure_ascii=False)
            with audit_file.open("a", encoding="utf-8") as f:
                f.write(entry + "\n")
        except Exception:
            pass  # 审计失败不影响工具执行

    @classmethod
    def get_schemas_sorted(cls) -> list[dict]:
        """C2 + R2: 输出确定性排序后的工具 schema 列表。

        C2: 排序键 name → description，同一组工具每次输出相同 JSON → Prefix Cache 稳定命中。

            SchemaFlattener 扁平化为点号表示法（deepseek 的 tool schema 深度容忍有限）。

        参考 Reasonix cache_shape.go:51-63
        """
        import json

        from src.repair.flatten import SchemaFlattener

        schemas = []
        for tool in cls._tools.values():
            params = {}
            if tool.spec and tool.spec.input_schema:
                params = tool.spec.input_schema
            if params and SchemaFlattener.should_flatten(params):
                params = SchemaFlattener.flatten(params)
            schemas.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": params,
            })

        schemas.sort(key=lambda s: (
            s["name"],
            s["description"],
        ))
        return schemas

    @classmethod
    def get_tool_count(cls) -> int:
        """当前注册的工具数量（用于 cache miss 诊断中的 tool_count 变化检测）"""
        return len(cls._tools)


# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════

class AgentSleepTool(BaseTool):
    name = "agent_sleep"
    description = "Agent 自主休眠: 等待指定秒数后自动唤醒 (25  SL-1)"

    spec = ToolSpec(
        name="agent_sleep",
        description="Put the calling agent to sleep for a specified duration. "
                    "The agent will automatically wake up after the duration. "
                    "Use when waiting for external conditions (training completion, "
                    "file generation, human approval). Auto-resumes via WAKE event.",
        capability="sleep",
        category=ToolCategory.EXECUTION,
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "发起休眠的 agent id (必填)"},
                "duration_s": {"type": "integer", "description": "休眠秒数 (1-86400)", "default": 60},
                "reason": {"type": "string", "description": "休眠原因 (日志用)", "default": "等待外部条件"},
                "wait_event": {"type": "string", "description": "可选: 额外等待的事件类型 (如 TRAIN_COMPLETE)"},
                "check_cmd": {"type": "string", "description": "可选: 唤醒后第一步验证脚本 (25 )"},
            },
            "required": ["agent_id"],
        },
        permissions=("readonly", "agent_self"),  # 所有 agent 可自主休眠
    )

    def execute(self, agent_id: str = "", duration_s: int = 60,
                reason: str = "等待外部条件", wait_event: str = "",
                check_cmd: str = "", **kwargs) -> Any:
        if not agent_id:
            return ToolResult.fail("agent_id 必填 (谁要睡?)")
        if not 1 <= duration_s <= 86400:
            return ToolResult.fail("duration_s 需在 1-86400")
        if not reason.strip():
            reason = "等待外部条件"
        try:
            from datetime import datetime, timedelta
            from src.agent.models import AgentStatus
            from src.events.types import make_event
            from src.server.api_server import get_agent_registry, get_event_bus

            registry = get_agent_registry()
            agent = registry.get(agent_id)
            if agent is None:
                # S6 审查修 (2026-08-06): 支持模板名 → 该模板活跃实例 (仿 B10 组名解析)。
                #   agent (LLM) 可能只知道模板名 (research) 而非实例 id (research_1)。
                # S6-2 (2026-08-06 P3): 多实例歧义 → 优先 RUNNING, 次 READY,
                #   多于一实例 → 要求显式传实例 id (避免 target 错位)。
                candidates: list[Any] = []
                for a in registry.list_agents():
                    if getattr(a, "template_id", "") != agent_id:
                        continue
                    st = getattr(getattr(a, "status", ""), "value", getattr(a, "status", ""))
                    if hasattr(st, "value"):
                        st = st.value if hasattr(st, "value") else str(st)
                    else:
                        st = str(st) if st else "unknown"
                    if st in ("running", "ready", "waiting", "created"):
                        candidates.append((a, st))
                if candidates:
                    # 优先 RUNNING > READY > 其他
                    for pref in ("running", "ready"):
                        match = next((a for a, st in candidates if st == pref), None)
                        if match:
                            agent = match
                            break
                    if agent is None and len(candidates) == 1:
                        agent = candidates[0][0]
                    elif agent is None and len(candidates) > 1:
                        ids = ", ".join(a.id for a, _ in candidates[:3])
                        return ToolResult.fail(
                            f"模板 {agent_id} 有多个活跃实例 ({ids}...), 请传实例 id")
            if agent is None:
                return ToolResult.fail(f"agent 不存在: {agent_id}")
            # S6 审查修 (2026-08-06): 内部一律用实例 id (模板名已解析为 agent.id) —
            #   曾 transition/payload/source 仍用原始模板名 "research" → registry 找不到 → 失败。
            #   返回保留调用方输入 (测试/调用方可继续用模板名)。
            real_id = agent.id

            wake_at = (datetime.now() + timedelta(seconds=duration_s)).isoformat(timespec="seconds")
            # S6-1 (2026-08-06 审查修): 状态机只允许 RUNNING→WAITING, agent 可能是
            #   CREATED/READY → 自动前置 READY→RUNNING (通过合法路径)
            cur_status = getattr(getattr(agent, "status", ""), "value",
                                 getattr(agent, "status", None))
            if hasattr(cur_status, "value"):
                cur_status = cur_status.value if hasattr(cur_status, "value") else str(cur_status)
            else:
                cur_status = str(cur_status) if cur_status else "unknown"
            if cur_status not in ("running",):
                try:
                    if cur_status in ("created", "ready"):
                        registry.transition(real_id, AgentStatus.READY)
                        registry.transition(real_id, AgentStatus.RUNNING)
                except ValueError:
                    pass
            try:
                registry.transition(real_id, AgentStatus.WAITING, wake_at=wake_at)
            except ValueError:
                return ToolResult.fail(f"agent {agent_id} 状态转换失败 (当前: {cur_status}, 可能已终止)")

            bus = get_event_bus()
            payload = {"agent": real_id, "reason": reason.strip(),
                       "check_cmd": check_cmd.strip(), "duration_s": duration_s}
            if wait_event.strip():
                payload["wait_event"] = wait_event.strip()
            evt = bus.publish(make_event(
                "AGENT_SLEEP", source=real_id, priority=2,
                wake_at=wake_at, payload=payload))
            try:
                registry.set_timer(real_id, wake_at, evt.id)
            except Exception as e:
                # S6-3 (2026-08-06 P3): 打 warning 而非静默 pass
                import logging
                logging.warning("agent_sleep set_timer 失败: %s %s", real_id, e)
            return ToolResult.ok({
                "agent_id": agent_id, "sleep_event_id": evt.id,
                "wake_at": wake_at, "duration_s": duration_s,
            }, tool="agent_sleep")
        except Exception as exc:
            return ToolResult.fail(f"agent_sleep 失败: {exc}")


# ── 注册内置工具 ──────────────────────────────────────────

ToolRegistry.register(GitTool())
ToolRegistry.register(ShellTool())
ToolRegistry.register(PythonTool())
ToolRegistry.register(Ros2Tool())
ToolRegistry.register(IsaacSimTool())
ToolRegistry.register(WandBTool())
ToolRegistry.register(PaperTool())

# 🆕 T3: 新工具注册
ToolRegistry.register(FileReadTool())
ToolRegistry.register(FileTreeTool())  # I-5 (44): 列目录 (只读, 项目继承白名单)
ToolRegistry.register(VisualAnalyzeTool())
ToolRegistry.register(FileWriteTool())
ToolRegistry.register(CodeSearchTool())
ToolRegistry.register(JobLaunchTool())
ToolRegistry.register(GpuMonitorTool())
ToolRegistry.register(DatasetInspectTool())
ToolRegistry.register(DataRegisterTool())
ToolRegistry.register(CheckpointTool())
ToolRegistry.register(TransferTool())
ToolRegistry.register(PlotTool())
ToolRegistry.register(MetricSummaryTool())
ToolRegistry.register(KbWriteTool())
ToolRegistry.register(WebSearchTool())
ToolRegistry.register(DocReadTool())
ToolRegistry.register(AgentSleepTool())


from .workspace_read import register_workspace_read_tools  # noqa: E402
register_workspace_read_tools()

# 🆕 N7 (2026-08-05): codex_exec — Codex CLI 降为 L6 工具层, 与 git/bash/python 平级
from .codex_exec import register_codex_exec  # noqa: E402
register_codex_exec()
