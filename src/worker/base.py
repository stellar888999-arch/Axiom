"""
Worker System — 专用任务执行器

第一阶段 (V0.1-V0.4) 采用 Worker 模式而非 Multi-Agent:
- Coding Worker: 基于 Codex CLI，代码修改/Debug/Git/测试
- Research Worker: 论文搜索/总结/知识库更新/方法对比
- Experiment Worker: 修改参数→启动实验→监控→分析→记录

每个 Worker 是独立可替换的执行单元。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkerConfig:
    """Worker 通用配置"""

    timeout_seconds: int = 3600
    max_retries: int = 3
    sandbox: bool = True  # 是否在沙箱中执行
    model: str = ""  # 使用的模型 (空 = 继承 Agent 的默认模型)
    tools: list[str] = field(default_factory=list)  # 可用的工具列表


class BaseWorker(ABC):
    """所有 Worker 的抽象基类"""

    worker_type: str = "base"
    config: WorkerConfig

    def __init__(self, config: WorkerConfig | None = None):
        self.config = config or WorkerConfig()

    @abstractmethod
    def run(self, task: Any, context: dict[str, Any]) -> Any:
        """执行任务，返回结果"""
        ...

    def can_handle(self, task: Any) -> bool:
        """判断是否能处理该任务"""
        return getattr(task, "worker_type", "") == self.worker_type

    def _preflight(self, task: Any) -> bool:
        """执行前检查 — 子类可覆盖"""
        return True

    def _cleanup(self, task: Any) -> None:
        """执行后清理 — 子类可覆盖"""
        pass


# ── Coding Worker ─────────────────────────────────────────


class CodingWorker(BaseWorker):
    """
    基于 Codex CLI 的代码执行 Worker。

    职责:
    - 修改代码 (写/编辑/重构)
    - Debug (分析错误→定位→修复)
    - Git 操作 (commit/push/branch)
    - 测试 (运行测试→分析失败→修复)

    输入: Task + Context + Constraints + Memory
    输出: Code Change + Explanation + Test Result
    """

    worker_type = "coding"

    def run(self, task: Any, context: dict[str, Any]) -> Any:
        self._preflight(task)
        try:
            result = self._execute_via_codex(task, context)
        except NotImplementedError:
            return {"status": "error", "worker": "coding",
                    "task_id": getattr(task, "id", "unknown"),
                    "message": "CodingWorker 已废弃 — 请走 Agent 主循环 codex_exec Tool"}
        self._cleanup(task)
        return result

    def _execute_via_codex(self, task: Any, context: dict[str, Any]) -> dict:
        """通过 Codex CLI 执行代码任务 — M4: 不再伪造成功, 改为明确报错。"""
        raise NotImplementedError(
            "CodingWorker 已废弃 (N8): 代码执行已迁移到 Interaction Layer 的 "
            "codex_exec Tool (src/worker/codex_worker.py)。请走 Agent 主循环。")


# ── Research Worker ───────────────────────────────────────


class ResearchWorker(BaseWorker):
    """
    科研知识 Worker。

    职责:
    - 搜索论文 (ArXiv / Semantic Scholar / Google Scholar)
    - 总结论文 (提取核心方法/结果/局限)
    - 更新知识库 (结构化笔记)
    - 对比方法 (表格化对比不同论文的方案)
    """

    worker_type = "research"

    def run(self, task: Any, context: dict[str, Any]) -> Any:
        self._preflight(task)
        try:
            result = self._research(task, context)
        except NotImplementedError:
            return {"status": "error", "worker": "research",
                    "task_id": getattr(task, "id", "unknown"),
                    "message": "ResearchWorker 已废弃 — 请走 Agent 主循环 + web_search/paper_search Tool"}
        self._cleanup(task)
        return result

    def _research(self, task: Any, context: dict[str, Any]) -> dict:
        """执行科研任务 — M4: 不再伪造成功, 改为明确报错。"""
        raise NotImplementedError(
            "ResearchWorker 已废弃 (N8): 科研任务已迁移到 Interaction Layer 的 "
            "web_search/paper_search/radar_search Tool。请走 Agent 主循环。")


# ── Experiment Worker ─────────────────────────────────────


class ExperimentWorker(BaseWorker):
    """
    实验管理 Worker — 重点模块。

    流程:
    修改参数 → 启动实验 → 监控结果 → 分析指标 → 记录经验

    与 DemoLab-VLA 项目对接时:
    - 修改训练超参 (lr/batch/epoch)
    - 启动 screen 训练
    - 监控 wandb / tensorboard
    - 分析 val loss 曲线
    - 记录实验到 04_TRAINING_LOG.md
    """

    worker_type = "experiment"

    def run(self, task: Any, context: dict[str, Any]) -> Any:
        self._preflight(task)
        try:
            result = self._run_experiment(task, context)
        except NotImplementedError:
            return {"status": "error", "worker": "experiment",
                    "task_id": getattr(task, "id", "unknown"),
                    "message": "ExperimentWorker 已废弃 — 请走 Agent 主循环 + train/eval Tool"}
        self._cleanup(task)
        return result

    def _run_experiment(self, task: Any, context: dict[str, Any]) -> dict:
        """执行实验管线 — M4: 不再伪造成功, 改为明确报错。"""
        raise NotImplementedError(
            "ExperimentWorker 已废弃 (N8): 实验任务已迁移到 Interaction Layer 的 "
            "train/eval Tool。请走 Agent 主循环。")

    def monitor(self, experiment_id: str) -> dict:
        """监控实验状态"""
        # TODO: 检查 screen 会话 / wandb 指标 / GPU 使用
        return {"experiment_id": experiment_id, "status": "unknown"}

    def analyze(self, experiment_id: str) -> dict:
        """分析实验结果"""
        # TODO: 解析训练日志，提取最佳 loss/epoch，生成报告
        return {"experiment_id": experiment_id, "best_loss": None}
