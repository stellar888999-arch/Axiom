"""codex_exec 工具 — Codex CLI 降为 L6 工具层 (N7, 01  L0 + 27 )。

与 git/bash/python 平级: 复杂代码任务交给 Codex CLI 在隔离 git worktree 中执行。
后端 = `src/worker/codex_worker.py` 的 CodexWorker (SDK 优先, CLI fallback + Popen 真杀)。

权限: coding agent direct_use (permissions.yaml) — 只有 coding 直接用, 其他角色走委托。

"""

from __future__ import annotations

from typing import Any

from .base import BaseTool
from .tool_spec import ToolSpec, ToolCategory, ToolCapability


class CodexExecTool(BaseTool):
    name = "codex_exec"
    description = "委托复杂代码任务给 Codex CLI (隔离 worktree 执行)"

    spec = ToolSpec(
        name="codex_exec",
        description=(
            "Execute complex coding tasks via the Codex CLI inside an isolated git worktree. "
            "Use for: multi-file refactors, bug fixes spanning modules, test-driven changes, "
            "anything too large for shell/python one-shots. Runs unattended "
            "(approval bypassed inside the isolated worktree; CMD_SAFE boundary holds outside). "
            "Returns the final response and the list of changed files."
        ),
        capability=ToolCapability.CODEX_EXEC,
        category=ToolCategory.EXECUTION,
        input_schema={
            "type": "object",
            "properties": {
                "task": {"type": "string",
                         "description": "自然语言编码任务 (要做什么/验收标准)"},
                "worktree": {"type": "boolean",
                             "description": "git worktree 隔离执行 (默认 true, 并发安全)",
                             "default": True},
                "context": {"type": "object",
                            "description": "额外上下文 (Memory 加载结果等), 注入临时文件"},
                "files": {"type": "array", "items": {"type": "string"},
                          "description": "要拷进 worktree 的额外文件列表"},
                "project_root": {"type": "string",
                                 "description": "仓库根目录 (默认 '.')"},
                "model": {"type": "string",
                          "description": "Codex 执行模型 (默认 deepseek-flash)"},
                "process_key": {"type": "string",
                                "description": "进程注册键 (agent_id) — 供真杀 kill"},
            },
            "required": ["task"],
        },
        permissions=("execute", "write"),
        timeout_s=600,
        cost_tier="api_costly",
        provider="codex",
        idempotent=False,   # 运行编码任务不可安全重试 (代码可能已被改)
        parallel_ok=True,   # 各自 worktree, 并发安全
    )

    def _run(self, **kwargs: Any):
        from src.worker.codex_worker import CodexWorker  # 延迟 import (worker 依赖重)

        task = str(kwargs.get("task", "")).strip()
        if not task:
            return self._fail("task 必填 (自然语言编码任务)")
        # P3-13 (2026-08-06): bool("false") 恒 True 的坑 — 前端/外部可能传字符串
        #   "false"/"0"/"no"/"off"。复用 api_server._as_bool 语义，内联避免循环依赖。
        _wt = kwargs.get("worktree", True)
        if isinstance(_wt, bool):
            use_worktree = _wt
        elif isinstance(_wt, (int, float)):
            use_worktree = bool(_wt)
        else:
            use_worktree = str(_wt).strip().lower() not in ("false", "0", "no", "off", "none", "")
        worker = CodexWorker(
            project_root=kwargs.get("project_root", "."),
            model=str(kwargs.get("model") or "deepseek-flash"),
        )
        result = worker.run(
            task=task,
            worktree=use_worktree,
            context=kwargs.get("context"),
            files=kwargs.get("files"),
            process_key=str(kwargs.get("process_key") or ""),
        )
        if not result.success:
            return self._fail(result.error or "codex 执行失败", provider="codex")
        return self._ok({
            "output": result.output,
            "files_changed": result.files_changed,
            "worktree_path": result.worktree_path,
            "duration_s": result.duration_s,
            "usage": result.usage,
        }, provider="codex")

    @staticmethod
    def _ok(output: dict, **meta):
        from .tool_spec import ToolResult
        return ToolResult.ok(output, **meta)

    @staticmethod
    def _fail(error: str, **meta):
        from .tool_spec import ToolResult
        return ToolResult.fail(error, **meta)


def register_codex_exec() -> None:
    """注册 codex_exec 到 ToolRegistry (base.py 底部调用)。"""
    from .base import ToolRegistry
    ToolRegistry.register(CodexExecTool())
