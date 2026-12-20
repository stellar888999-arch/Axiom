"""
安全执行层 — 确定性命令执行契约 (CMD_SAFE)

铁律: 命令执行边界由确定性系统代码控制，不依赖 LLM 分类器 / 外部审批。
对应: CLAUDE.md 铁律 4 (LLM 不是系统本体) + 27_TOOL_LAYER.md (结构化 I/O)


三层防线:
  1. shell=False 恒真           → 无 shell 解释器注入面 (; && | > $() 失去语义)
  2. executable 白名单          → 只允许已知安全程序，排除一切解释器
  3. 危险操作 → requires_approval → 默认不执行，人工桥批准后重放 (确定性规则，非 LLM 判断)

本模块 = 工具层的唯一 subprocess 出口。任何工具不得绕过 run_safe 直接调 subprocess。
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════════════
# 白名单 — 由确定性代码维护，LLM 无法绕过
# ═══════════════════════════════════════════════════════════════

# ShellTool 允许的可执行文件 (basename)。
# ⚠️ 排除一切解释器 (python/bash/sh/node/perl/ruby/powershell/cmd) —
#    解释器可执行任意代码，必须走 PythonTool 的危险扫描 + 审批。
# P2 (2026-08-06): 移除 git/pip/awk/sed — 可架空安全审批门:
#   git → GitTool 白名单控制; pip → PythonTool 危险扫描; awk/sed → 图灵完备可执行代码
SHELL_ALLOWLIST: frozenset[str] = frozenset({
    "echo", "ls", "cat", "grep", "head", "tail", "wc", "sort", "uniq",
    "mkdir", "cp", "mv", "touch", "find", "diff",
    "curl", "wget", "tar", "unzip", "zip", "gzip",
    "file", "du", "df", "date", "which", "env", "ps", "free", "nvidia-smi",
})

# GitTool 允许的 git 子命令 — 查询/提交/同步类。
# ⚠️ 破坏性/状态切换类 (reset/clean/rebase/checkout/merge/rm/mv/gc…) 全部不入白名单:
#    需切换分支/丢弃改动 → 走 codex_worker 固定命令 (worktree 隔离) 或人工审批。
GIT_ALLOWLIST: frozenset[str] = frozenset({
    "status", "log", "diff", "show", "branch", "describe", "rev-parse",
    "add", "commit", "push", "pull", "fetch", "remote", "tag",
    "ls-files", "blame", "grep", "config", "stash",
})

# 即使 op 在白名单，也禁止的危险 flag (push -f / commit --amend 等)
GIT_FORBIDDEN_FLAGS: frozenset[str] = frozenset({
    "--force", "-f", "--hard", "--soft", "--mixed", "--amend",
    "--no-verify", "--prune-tags", "--delete", "-d", "-D",
})

# shell 元字符 — shell=False 下它们是普通参数，但出现在命令行中通常是注入信号，
# 直接拒绝 (宁可误杀，不做解析)。
SHELL_METACHARS: re.Pattern[str] = re.compile(r"[;&|><`]|\$\(|\\\$")

# Python 脚本中的危险模式 → 需人工审批
PY_DANGEROUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"os\.(system|popen|fork|kill|remove|unlink|rmdir|removedirs|chmod|chown|makedirs)\b"),
     "os 系统级/删除操作"),
    (re.compile(r"shutil\.(rmtree|move|copy|copyfile|unpack_archive)\b"), "shutil 文件操作"),
    (re.compile(r"import\s+subprocess|subprocess\.[A-Za-z_]+"), "嵌套子进程执行"),
    (re.compile(r"import\s+(requests|urllib|socket|http\.client|ftplib|smtplib)\b|urllib\.(request|parse)"),
     "网络外传 (数据可能离开本地)"),
    (re.compile(r"import\s+(ctypes|cffi)\b"), "原生代码加载"),
    (re.compile(r"\bopen\(\s*['\"](?:/[^'\"]*|[A-Za-z]:[\\/])"), "绝对路径文件读写"),
    (re.compile(r"\bPath\(\s*['\"](?:/[^'\"]*|[A-Za-z]:[\\/])"), "绝对路径 Path 操作"),
    (re.compile(r"r?['\"][^'\"]*\.\./\.\./"), "越界相对路径 (../../)"),
]

# Python 脚本允许的工作目录边界外引用检测
PY_FORBIDDEN_CWD_ESCAPE: re.Pattern[str] = re.compile(r"os\.chdir\s*\(|chdir\s*\(\s*['\"]\.\.+")


# ═══════════════════════════════════════════════════════════════
# 执行结果
# ═══════════════════════════════════════════════════════════════

@dataclass
class SafeResult:
    """run_safe 结果"""
    returncode: int
    stdout: str = ""
    stderr: str = ""
    error: str = ""          # 非空 = 未执行 (拒绝/白名单/超时)
    approval_required: str = ""  # 非空 = 危险操作，需审批 (未执行)
    sha256: str = ""          # 命令/脚本 hash (审计)


# ═══════════════════════════════════════════════════════════════
# 核心执行器
# ═══════════════════════════════════════════════════════════════

def python_command() -> str:
    """ 2026-08-17 (Linux 迁移, 用户拍板 WSL2 验证): 跨平台 Python 解释器
    命令 — Windows 惯例 `python` (py launcher), POSIX (Ubuntu/WSL 等) 惯例
    `python3` (无 `python` 别名)。曾三处硬编码 "python" → POSIX 上
    FileNotFoundError (WSL 基线测试 test_job_launch_script_within_boundary_ok 实测)。
    allowlist 需同时含 python/python3 (见调用处)。"""
    if os.name == "nt":
        return "python"
    return "python3"


def run_safe(
    args: list[str],
    *,
    cwd: str | Path | None = None,
    timeout: int = 60,
    allowlist: frozenset[str] | None = None,
) -> SafeResult:
    """唯一受控的 subprocess 出口。

    - shell=False 恒真 (无 shell 注入面)
    - 第一 token 必须在 allowlist 白名单
    - 超时 / 不存在 → 结构化错误
    """
    sha = hashlib.sha256(" ".join(args).encode("utf-8")).hexdigest()[:16]

    if not args:
        return SafeResult(returncode=-1, error="empty command", sha256=sha)

    exe = Path(args[0]).name.lower()
    if allowlist is not None and exe not in allowlist:
        return SafeResult(
            returncode=-1,
            error=f"executable '{exe}' 不在白名单，拒绝执行 (确定性执行契约)",
            sha256=sha,
        )

    try:
        result = subprocess.run(
            args, shell=False, capture_output=True, text=True,
            timeout=timeout, cwd=str(cwd) if cwd else None,
        )
        return SafeResult(
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            sha256=sha,
        )
    except subprocess.TimeoutExpired:
        return SafeResult(returncode=-1, error=f"timeout after {timeout}s", sha256=sha)
    except FileNotFoundError:
        return SafeResult(returncode=-1, error=f"executable not found: {exe}", sha256=sha)
    except OSError as e:
        return SafeResult(returncode=-1, error=f"exec failed: {e}", sha256=sha)


# ═══════════════════════════════════════════════════════════════
# Git 命令白名单化
# ═══════════════════════════════════════════════════════════════

def parse_git_op(command: str) -> str:
    """提取 git 子命令 (第一个非 flag token)。空 → "status" 兜底。"""
    for tok in shlex.split(command):
        if not tok.startswith("-"):
            return tok
    return "status"


def check_git_command(command: str, *, allowlist=frozenset(), forbidden=frozenset()) -> str | None:
    """校验 git 命令字符串。返回错误信息 (None = 通过)。

    校验: op 在白名单 + 无危险 flag。
    """
    tokens = shlex.split(command)
    if not tokens:
        return None  # 空命令 → status 兜底

    op = parse_git_op(command)
    if op not in allowlist:
        return (f"git 子命令 '{op}' 不在白名单 (破坏性/切换类需人工审批): "
                f"允许 {sorted(allowlist)}")

    for tok in tokens:
        if tok in forbidden:
            return f"git flag '{tok}' 被禁止 (破坏性参数)"

    # 危险组合防御: checkout/switch/restore 不入白名单，但再兜底一层
    if op in ("push",) and any("force" in t for t in tokens):
        return "git push --force 被禁止 (覆盖远程历史)"
    if op in ("commit", "add") and "--pathspec-from-file" in tokens:
        return "git commit/add --pathspec-from-file 被禁止"

    return None


# ═══════════════════════════════════════════════════════════════
# Shell 命令白名单化
# ═══════════════════════════════════════════════════════════════

def check_shell_command(command: str, *, allowlist=frozenset()) -> str | None:
    """校验 shell 命令字符串。返回错误信息 (None = 通过)。

    shell=False 执行 + 白名单 executable。shell 元字符出现 → 拒绝 (注入信号)。
    """
    if not command.strip():
        return None

    if SHELL_METACHARS.search(command):
        return "命令含 shell 元字符 (; & | > < ` $()), 已拒绝 — 如需多条命令请拆分调用"

    tokens = shlex.split(command)
    if not tokens:
        return None
    exe = Path(tokens[0]).name.lower()
    if exe not in allowlist:
        return f"executable '{exe}' 不在 shell 白名单 — 解释器/删除类操作需人工审批"

    return None


# ═══════════════════════════════════════════════════════════════
# Python 脚本危险扫描
# ═══════════════════════════════════════════════════════════════

def scan_python_script(script: str, *, workdir: str | Path | None = None) -> str | None:
    """扫描 Python 脚本的危险模式。返回需审批的原因 (None = 安全可执行)。"""
    if not script.strip():
        return None

    for pattern, reason in PY_DANGEROUS_PATTERNS:
        if pattern.search(script):
            return f"脚本含危险模式: {reason} — 需人工审批 (确定性权限规则)"

    if workdir is not None and PY_FORBIDDEN_CWD_ESCAPE.search(script):
        return "脚本含 chdir(../) 越出工作目录 — 需人工审批"

    return None


def script_sha256(script: str) -> str:
    return hashlib.sha256(script.encode("utf-8")).hexdigest()[:16]
