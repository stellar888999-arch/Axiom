"""
ToolSpec 契约 — 科研工具规范化接口



每个工具 = ToolSpec (做什么) + Provider (怎么实现)
换服务商 = 只改 providers.yaml，不动代码
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ═══════════════════════════════════════════════════════════════
# ToolSpec — 工具能力契约
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ToolSpec:
    """工具能力声明 — 每个工具必须定义此契约。

    这是工具层的"类型系统"——ToolRegistry 通过 ToolSpec 做能力发现，
    Agent Controller 通过 ToolSpec 做路由决策，Model Router 参考 ToolSpec 选模型。
    """

    name: str                     # 唯一名称 (snake_case)
    description: str              # 给 LLM 的工具选择描述

    # ── 能力声明 ──
    capability: str               # 能力标识 → Registry 能力发现
    category: str                 # 工具分类 (代码/执行/数据/实验/分析/论文/感知/具身)

    # ── 结构化 I/O ──
    input_schema: dict = field(default_factory=lambda: {
        "type": "object",
        "properties": {},
    })
    output_type: str = "text"     # "text" | "structured" | "image" | "file"
    output_schema: dict = field(default_factory=dict)  # structured 输出时的结构

    # ── 成本 & 调度 ──
    cost_tier: str = "free"       # "free" | "local" | "api_cheap" | "api_costly"
    timeout_s: int = 60           # 默认超时 (秒)
    parallel_ok: bool = True      # 是否可并发调用
    idempotent: bool = True       # 是否可安全重试 (决定 A 重试策略)

    # ── 权限 ──
    permissions: tuple[str, ...] = ()  # "readonly" | "write" | "execute" | "network"

    # ── Provider 绑定 ──
    provider: str = ""            # 指向 providers.yaml 的 provider 名 (为空=本地)

    # ── 其他 ──
    examples: tuple[str, ...] = ()     # 使用示例 (给 LLM 参考)
    tags: tuple[str, ...] = ()         # 搜索/分类标签


# ═══════════════════════════════════════════════════════════════
# 工具分类常量
# ═══════════════════════════════════════════════════════════════

class ToolCategory:
    """工具分类 — 对应 27_TOOL_LAYER.md  的 8 类"""
    CODE = "code"           # 代码 & 仓库: git, file_read, file_write, code_search
    EXECUTION = "execution" # 执行 & 计算: shell, python, job_launch, gpu_monitor
    DATA = "data"           # 数据: dataset_inspect, data_register
    EXPERIMENT = "experiment"  # 实验生命周期: train, eval, checkpoint, wandb
    ANALYSIS = "analysis"   # 分析 & 可视化: plot, metric_summary
    PAPER = "paper"         # 论文 & 知识: paper_search, paper_read, kb_write
    PERCEPTION = "perception"  # 感知: web_search, visual_analyze, doc_read
    EMBODIED = "embodied"   # 具身: ros2, isaac_sim


# ═══════════════════════════════════════════════════════════════
# ToolResult — 结构化输出
# ═══════════════════════════════════════════════════════════════

@dataclass
class ToolResult:
    """工具执行结果 — 结构化 + 元数据。

    output 按 ToolSpec.output_schema 结构化，
    metadata 记录 provider/耗时/成本/重试次数。
    """
    success: bool
    output: str | dict | None = None      # 结构化输出 (output_schema 定义)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=lambda: {
        "provider": "",
        "latency_ms": 0,
        "cost_tier": "free",
        "retries": 0,
    })

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def ok(cls, output: str | dict, **meta) -> "ToolResult":
        """快捷成功"""
        return cls(success=True, output=output, metadata={**cls._default_meta(), **meta})

    @classmethod
    def fail(cls, error: str, **meta) -> "ToolResult":
        """快捷失败"""
        return cls(success=False, error=error, metadata={**cls._default_meta(), **meta})

    @staticmethod
    def _default_meta() -> dict:
        return {"provider": "", "latency_ms": 0, "cost_tier": "free", "retries": 0}


# ═══════════════════════════════════════════════════════════════
# 工具注册扩展 (能力发现 + 权限过滤)
# ═══════════════════════════════════════════════════════════════

class ToolCapability:
    """工具能力常量 — 供 Registry 能力发现 + 模型路由参考"""
    VERSION_CONTROL = "version_control"
    FILE_READ = "file_read"
    FILE_TREE = "file_tree"     # I-5 (44): 列目录 (只读, 子项目继承父路径白名单)
    FILE_WRITE = "file_write"
    CODE_SEARCH = "code_search"
    SHELL_EXEC = "shell_exec"
    PYTHON_EXEC = "python_exec"
    CODEX_EXEC = "codex_exec"   # N7: Codex CLI 复杂代码任务 (隔离 worktree)
    JOB_LAUNCH = "job_launch"
    GPU_MONITOR = "gpu_monitor"
    DATASET_INSPECT = "dataset_inspect"
    DATA_REGISTER = "data_register"

    CHECKPOINT = "checkpoint"
    EXPERIMENT_TRACK = "experiment_track"
    PLOT = "plot"
    METRIC_SUMMARY = "metric_summary"
    PAPER_SEARCH = "paper_search"
    PAPER_READ = "paper_read"
    KB_WRITE = "kb_write"
    TRANSFER = "transfer"   # 33: 跨项目经验迁移 (query/borrow)
    WEB_SEARCH = "web_search"
    VISUAL_ANALYZE = "visual_analyze"
    DOC_READ = "doc_read"
    ROS2 = "ros2"
    ISAAC_SIM = "isaac_sim"
