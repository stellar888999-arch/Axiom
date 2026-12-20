"""


LLM Pro 生成 plan（每项含: task_id / assignee_template / desc / dep / accept 验收标准 /
cost_tier 价值档 / estimated_cost 成本估算）。无 key / 失败回退确定性模板。


    [{"task_id", "assignee_template", "desc", "dep": [], "accept": [], "cost_tier", "estimated_cost"}]


"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.model_adapter.responses import PRO_MODEL, pro_available

logger = logging.getLogger(__name__)
VALID_TEMPLATES = ("coding", "research", "experiment", "archiver", "sub_research")
VALID_TIERS = ("low", "medium", "high")


def _clean_json(text: str) -> str:
    """从 LLM 输出中提取 JSON 数组（剥 markdown 围栏/前后杂文本）。"""
    text = text.strip()
    m = re.search(r"\[\s*\{.*\}\s*\]", text, re.S)
    if m:
        return m.group(0)
    return text


def _sanitize_plan(raw: Any) -> list[dict]:
    """清洗 LLM 输出为规范 plan — 未知模板/tier 修正，字段缺省补默认。"""
    plan: list[dict] = []
    if not isinstance(raw, list):
        return plan
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        tpl = item.get("assignee_template", "coding")
        if tpl not in VALID_TEMPLATES:
            tpl = "coding"
        tier = item.get("cost_tier", "medium")
        if tier not in VALID_TIERS:
            tier = "medium"
        desc = str(item.get("desc", "")).strip() or f"子任务 {i + 1}"
        plan.append({
            "task_id": str(item.get("task_id") or f"t{i + 1}"),
            "assignee_template": tpl,
            "desc": desc,
            "dep": [str(d) for d in (item.get("dep") or [])],
            "accept": [str(a) for a in (item.get("accept") or [])],
            "cost_tier": tier,
            "estimated_cost": int(item.get("estimated_cost") or 0),
        })
    return plan


def default_plan(goal: str, project: str = "") -> list[dict]:
    """确定性回退 plan — 通用三段: 调研 → 实现 → 归档（依赖链）。"""
    goal_slug = (goal or "目标")[:30]
    return [
        {
            "task_id": "t1",
            "assignee_template": "research",
            "desc": f"调研 {goal_slug} 的技术方案与现状（对比 ≥2 方案，引用来源）",
            "dep": [],
            "accept": ["对比 ≥2 方案", "引用来源"],
            "cost_tier": "medium",
            "estimated_cost": 8000,
        },
        {
            "task_id": "t2",
            "assignee_template": "coding",
            "desc": f"实现 {goal_slug} 的核心部分（按 t1 调研结论，worktree 内开发）",
            "dep": ["t1"],
            "accept": ["编译通过", "核心逻辑单测覆盖"],
            "cost_tier": "high",
            "estimated_cost": 15000,
        },
        {
            "task_id": "t3",
            "assignee_template": "experiment",
            "desc": f"验证 {goal_slug} 结果并产出实验报告（指标 + 对比）",
            "dep": ["t2"],
            "accept": ["实验指标记录", "对比结论"],
            "cost_tier": "medium",
            "estimated_cost": 6000,
        },
    ]


def build_planner(service=None):
    """构造分解函数 — Pro 模型可用时调用 MuzeAI，否则使用确定性模板。"""
    try:
        from ..deepseek.service import DeepSeekService
        if service is not None and service.available():
            return _llm_decompose_factory(service)
        if service is None and pro_available():
            return _llm_decompose_factory(DeepSeekService(model=PRO_MODEL))
    except Exception:
        logger.warning("Planner provider setup failed; using the deterministic plan")
    return default_plan


class PlannerPipeline:
    """planner 管理层的事件消费者 (42 P1-1/P1-2 修正).


    → 本 pipeline (consumer=planner) 消费 → LLM Pro 分解 → PLAN_READY 回 main。
    planner 不再被 main 内部函数化同步调用 — 它是独立事件消费者。


    改为: drain 立即 ack COLLAB_STARTED → 后台线程跑 LLM → 完成发 PLAN_READY (非阻塞)。
    """

    def __init__(self, bus, planner=None, consumer_id: str = "planner",
                 max_workers: int = 2):
        self.bus = bus
        self.planner = planner or build_planner()
        self.consumer_id = consumer_id
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=max_workers,
                                        thread_name_prefix="planner")

    def drain(self, limit: int = 10) -> int:
        events = self.bus.consume(self.consumer_id,
                                  capabilities={"planning"},
                                  event_types={"COLLAB_STARTED"}, limit=limit)
        handled = 0
        for evt in events:
            if evt.type != "COLLAB_STARTED":
                continue
            # 立即 ack (主循环不阻塞) → 后台线程 LLM 分解
            self._pool.submit(self._handle, evt)
            self.bus.ack(self.consumer_id, evt.id)
            handled += 1
        return handled

    def _handle(self, evt: "Event") -> None:
        from ..events.types import make_event

        payload = evt.payload
        collab_id = payload.get("collab_id")
        goal = payload.get("goal", "")
        project = payload.get("project", "")
        budget = int(payload.get("budget_estimate") or 0)
        try:
            plan = self.planner(goal, project, budget)  # planner 的大脑 (LLM Pro / 回退)
        except Exception:
            plan = default_plan(goal, project)  # 失败回退确定性, 不卡协作
        self.bus.publish(make_event(
            "PLAN_READY", source=self.consumer_id, priority=4, target="main",
            payload={"collab_id": collab_id, "plan": plan, "budget_estimate": budget}))


def _llm_decompose_factory(svc, *, allow_fallback=True):
    """LLM Pro 版 decompose — 结构化 JSON 生成 plan（失败回退确定性）。"""
    from ..model_adapter.base import ModelMessage

    PROMPT_TMPL = (
        "你是任务规划 Agent。把下面这个目标分解成可并行/可串行的子任务清单，返回 JSON 数组。\n"
        "每项字段: task_id(如 t1), assignee_template(仅限 coding|research|experiment|archiver|sub_research), "
        "desc(中文描述), dep(依赖的 task_id 数组), accept(验收标准字符串数组), "
        "cost_tier(仅限 low|medium|high), estimated_cost(估算 token 成本整数)。\n"
        "要求: 依赖要合理（有依赖的子任务等前置完成）；每项必须有可验收的 accept；"
        "低价值机械活标 low，高价值/复杂标 high。\n\n"
        "目标: {goal}\n项目: {project}\n\n只输出 JSON 数组，不要多余文字。"
    )

    def decompose(goal: str, project: str = "", budget_estimate: int = 0) -> list[dict]:
        try:
            prompt = PROMPT_TMPL.format(goal=goal, project=project)
            resp = svc.complete([ModelMessage(role="user", content=prompt)],
                                temperature=0.3, max_tokens=2000)
            plan = _sanitize_plan(json.loads(_clean_json(resp.content or "")))
            if plan:
                return plan
            raise ValueError("Planner returned an empty plan")
        except Exception:
            if not allow_fallback:
                raise
            logger.warning("Planner request failed; using the deterministic plan")
        return default_plan(goal, project)

    return decompose
