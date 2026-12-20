"""



  Q1 注册方式:  混合注册（Static Core + Dynamic Worker Pool + Temporary Instance Pool）
  Q3 生命周期:  Identity 永久 + Instance 变化（Docker Image/Container 类比）
  Q5 模板化:    Agent Template + Runtime Config + Memory = Agent Instance

"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class AgentStatus(Enum):
    """Agent 生命周期五态 (21  Q1)。"""

    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    PAUSED = "paused"
    TERMINATED = "terminated"


# 五态迁移表 — 非法迁移直接拒绝（状态机严格化，防幽灵 Agent）
TRANSITIONS: dict[AgentStatus, set[AgentStatus]] = {
    AgentStatus.CREATED: {AgentStatus.READY, AgentStatus.TERMINATED},
    AgentStatus.READY: {AgentStatus.RUNNING, AgentStatus.TERMINATED},
    AgentStatus.RUNNING: {AgentStatus.WAITING, AgentStatus.PAUSED,
                          AgentStatus.READY, AgentStatus.TERMINATED},
    AgentStatus.WAITING: {AgentStatus.READY, AgentStatus.RUNNING, AgentStatus.TERMINATED},
    AgentStatus.PAUSED: {AgentStatus.READY, AgentStatus.TERMINATED},
    AgentStatus.TERMINATED: set(),
}


def is_valid_transition(src: AgentStatus, dst: AgentStatus) -> bool:
    return dst in TRANSITIONS.get(src, set())


class AgentPool(Enum):
    """三池 (21  Q1)。"""

    STATIC_CORE = "static_core"      # main/planner/memory_manager — 人类才能改
    WORKER = "worker"                # Main spawn，长期任务
    TEMPORARY = "temporary"          # 评审小组等，用完即杀


@dataclass
class AgentTemplate:
    """Agent 模板 (21  Q2 Template Layer — 静态 yaml)。"""

    template_id: str
    role: str
    description: str
    capabilities: list[str]
    pool: AgentPool
    system_prompt_ref: str = ""
    model_hint: str = "flash"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pool"] = self.pool.value
        return d


@dataclass
class AgentIdentity:
    """Agent Identity — 永久实体 (21  Q3)。Instance 变化体现在 status/wake_at 等运行时字段。"""

    id: str
    template_id: str
    name: str
    role: str
    capabilities: list[str] = field(default_factory=list)
    pool: AgentPool = AgentPool.WORKER
    manager_id: str = "main"
    status: AgentStatus = AgentStatus.CREATED
    memory_id: str | None = None
    model_hint: str = "flash"
    created_time: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    last_active: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    wake_at: str | None = None
    timer_event_id: str | None = None   # waiting 时: 指向 AGENT_SLEEP 事件 (对账用)
    project: str = ""                   # I-5 (44): 归属项目名 (空=框架级, 无项目绑定) — agent 只读工具据此解析父路径白名单

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["pool"] = self.pool.value
        d["status"] = self.status.value
        d["capabilities"] = json.dumps(self.capabilities, ensure_ascii=False)
        return d

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "AgentIdentity":
        data = dict(row)
        data["pool"] = AgentPool(data.get("pool", "worker"))
        data["status"] = AgentStatus(data.get("status", "created"))
        caps = data.get("capabilities")
        data["capabilities"] = json.loads(caps) if isinstance(caps, str) else (caps or [])
        return cls(**data)


class VisibilityPolicy:
    """Agent 可见性策略 (21  Q4)。

    控制面语义: default=manager_only → 只有目标 agent 的 manager 可见它；
    allow 映射 = 按 target role → 允许的 viewer role 列表。
    路由时 Registry 用它过滤"谁有资格接这个 capability 事件"。
    """

    def __init__(self, default: str = "manager_only",
                 allow: dict[str, list[str]] | None = None):
        self.default = default
        self.allow = allow or {}

    def can_see(self, viewer_id: str, target: AgentIdentity) -> bool:
        """viewer 能否看到 target。"""
        if viewer_id == target.id:            # 自己永远可见
            return True
        if viewer_id == target.manager_id:    # manager 可见
            return True
        if self.default == "all":             # 全开放
            return True
        allowed = self.allow.get(target.role, [])
        return viewer_id in allowed

    def filter(self, viewer_id: str, agents: list[AgentIdentity]) -> list[AgentIdentity]:
        return [a for a in agents if self.can_see(viewer_id, a)]

    def to_dict(self) -> dict[str, Any]:
        return {"default": self.default, "allow": self.allow}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisibilityPolicy":
        return cls(default=data.get("default", "manager_only"),
                   allow=data.get("allow", {}))




DEFAULT_TEMPLATES: dict[str, AgentTemplate] = {
    "main": AgentTemplate(
        template_id="main", role="main", description="主协调 agent",

        capabilities=["coordinate", "decision", "commit"], pool=AgentPool.STATIC_CORE,
        system_prompt_ref="templates/main.md", model_hint="pro"),  # MF1: main 固定 Pro
    "planner": AgentTemplate(
        template_id="planner", role="planner", description="规划 agent",
        capabilities=["planning"], pool=AgentPool.STATIC_CORE,
        system_prompt_ref="templates/planner.md", model_hint="pro"),  # 38 C2: 规格 26 planner=Pro
    "memory_manager": AgentTemplate(
        template_id="memory_manager", role="memory_manager", description="Memory 写锁消费者",
        capabilities=["memory", "commit"], pool=AgentPool.STATIC_CORE,
        system_prompt_ref="templates/memory_manager.md", model_hint="flash"),
    "coding": AgentTemplate(
        template_id="coding", role="coding_agent", description="代码执行 worker",
        capabilities=["coding", "debug"], pool=AgentPool.WORKER,
        system_prompt_ref="templates/coding.md", model_hint="flash"),  # 38 C2: 规格 26 coding=Flash
    "research": AgentTemplate(
        template_id="research", role="research_agent", description="调研 worker",
        capabilities=["research", "evaluation"], pool=AgentPool.WORKER,
        system_prompt_ref="templates/research.md", model_hint="flash"),
    "experiment": AgentTemplate(
        template_id="experiment", role="experiment_agent", description="实验监控 worker",
        capabilities=["evaluation", "training_monitor"], pool=AgentPool.WORKER,
        system_prompt_ref="templates/experiment.md", model_hint="flash"),
}


def load_templates(path: str | Path | None = None) -> dict[str, AgentTemplate]:
    """加载 config/agent_templates.yaml 覆盖默认模板（YAML 缺失时回落默认）。

    与 providers.py 相同的 YAML/fallback 双解析 idiom。
    """
    templates = {k: v for k, v in DEFAULT_TEMPLATES.items()}
    if path is None:
        from src.paths import PROJECT_ROOT
        path = PROJECT_ROOT / "config/agent_templates.yaml"
    path = Path(path)
    if not path.exists():
        return templates

    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception:
        return templates
    if not isinstance(data, dict):
        return templates

    for tid, cfg in data.items():
        if not isinstance(cfg, dict):
            continue
        try:
            templates[tid] = AgentTemplate(
                template_id=tid,
                role=cfg.get("role", tid),
                description=cfg.get("description", ""),
                capabilities=cfg.get("capabilities", []),
                pool=AgentPool(cfg.get("pool", "worker")),
                system_prompt_ref=cfg.get("system_prompt_ref", ""),
                model_hint=cfg.get("model_hint", "flash"),
            )
        except ValueError:
            continue
    return templates


def _project_key(project: str) -> str:
    """项目路径 → id 短名 (路径末段; 空/根 → 'root'; 保留中文/希腊字母/常见符号).

    53_AGENT_ID_REFACTOR (2026-08-14): id 用 project 末段 (如 DemoArm), 保证可读
    且稳定 (路径变化不换号 — 只要末段不变)。

    (main@-0.5-- 不可读)。现保留中文 (U+4E00-9FFF) 与希腊字母 (U+0370-03FF, 含 π),
    其余非法字符仍替换为 '-'; id 白名单同步放开 (is_valid_agent_id)。
    """
    if not project:
        return "root"
    p = str(project).replace("\\", "/").rstrip("/")
    name = p.rsplit("/", 1)[-1] or "root"
    name = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff\u0370-\u03ff]", "-", name)
    return name or "root"


def next_agent_id(template_id: str, existing_ids: set[str], *,
                  project: str = "", temporary: bool = False) -> str:
    """生成自描述 agent id (53_AGENT_ID_REFACTOR, 2026-08-14):
      - 项目实例 (core/worker 带 project): `{role}@{project_name}` — 冲突加 `-2`
      - 全局实例 (worker 无 project): `{role}:g` — 冲突加序号
      - 临时实例 (评审小组): `{role}:{uuid8}` — uuid 防跨会话冲突
    旧格式 (`{role}_N`) 不再生成; 解析层兼容存量旧 id (清零点前)。
    """
    role = template_id.replace("_", "-") if template_id == "memory_manager" else template_id
    if temporary:
        import uuid
        return f"{role}:{uuid.uuid4().hex[:8]}"
    if project:
        base = f"{role}@{_project_key(project)}"
        if base not in existing_ids:
            return base
        i = 2
        while f"{base}-{i}" in existing_ids:
            i += 1
        return f"{base}-{i}"
    base = f"{role}:g"
    if base not in existing_ids:
        return base
    i = 2
    while f"{role}:g{i}" in existing_ids:
        i += 1
    return f"{role}:g{i}"


def checkpoint_entries(agent: AgentIdentity, task_state: dict[str, Any],
                       todo: list[str], key_conclusions: list[str],
                       memory_retrieval_keys: list[str]) -> dict[str, Any]:
    """checkpoint 物理规范 (21  Q1 / 28 S9): {task_state, todo, key_conclusions, memory_retrieval_keys}。"""
    return {
        "agent_id": agent.id,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "status": agent.status.value,
        "task_state": task_state,
        "todo": todo,
        "key_conclusions": key_conclusions,
        "memory_retrieval_keys": memory_retrieval_keys,
    }


def is_valid_agent_id(agent_id: str) -> bool:
    """agent id 白名单 (53 重构后): 字母/数字/_/-/@/:/. + 中文 + 希腊字母(π), 不含路径分隔符。

    新格式: `role@project` (项目实例, project 可含中文如 main@ExamplePaper) /
    `role:g`|`role:g2` (全局) / `role:uuid8` (临时); 兼容存量旧格式 `role_N`。
    """
    return bool(re.fullmatch(r"[a-zA-Z0-9_@:.\-\u4e00-\u9fff\u0370-\u03ff]+", agent_id))
