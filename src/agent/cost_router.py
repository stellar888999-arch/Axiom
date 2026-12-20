"""


原缺口 (38 审计 #5): model_hint 只存注册表 + 传给前端展示，从不参与真实选模型。
本模块把成本优化收进调度架构:

    Task 进来
      ├─ low/机械   → flash (或当工具跑, 不开 Agent)
      ├─ medium     → flash + 显式 verify 阶段
      └─ high/难 debug → pro / reasoner

价值由 payload 显式标注 (task_value) 或按失败检测自动升级 (R4 StormBreaker



"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.agent.api_loop import MODEL_HINT_TO_ID



VALUE_TIERS: dict[str, str] = {
    "low": "flash",
    "mechanical": "flash",
    "medium": "flash",        # medium 用 flash + verify 阶段 (executor 验)
    "high": "pro",
    "debug": "pro",           # 方向性失败/难 debug → Pro
    "critical": "reasoner",
}

# 模板 → 默认 tier (来自 config/agent_templates.yaml model_hint 的等价映射)
# 42 P3-3: 补 archiver/sub_research/reviewer — 此前缺 → 被归一化 coding (路由语义错)
TEMPLATE_DEFAULT_TIER: dict[str, str] = {
    "coding": "flash",
    "research": "flash",
    "experiment": "flash",
    "planner": "pro",
    "main": "pro",
    "memory_manager": "flash",
    "archiver": "flash",
    "sub_research": "flash",
    "reviewer": "flash",
}

# tier → 实际模型名 (26_MODEL_ROUTING 角色→模型映射, 与 config 一致)
TIER_MODEL = MODEL_HINT_TO_ID


@dataclass
class CostRoute:
    """一次任务的成本路由结果。"""
    template: str            # 执行模板 (coding/research/experiment)
    tier: str                # flash/pro/reasoner
    model: str               # 实际模型名 (executor 用)
    verify: bool = False     # 是否需要显式 verify 阶段 (medium+)
    wait_reason: str = ""    # rate limit 等待原因 (非空 = 需缓排)


class CostRouter:
    """成本感知路由 — 任务价值/失败检测 → 模型 tier → 模型名。

    rate limit 窗口: 记录最近 N 秒内 429 次数, 超过阈值标记缓排。
    """

    def __init__(self, rate_limit_window_s: int = 60,
                 rate_limit_threshold: int = 5):
        self._rate_hits: list[float] = []           # 最近 429 时间戳
        self._window = rate_limit_window_s
        self._threshold = rate_limit_threshold

    # ── 主路由 ──────────────────────────────────────────

    def route(self, payload: dict, *, failed_count: int = 0) -> CostRoute:
        """根据任务价值 + 失败次数 → 路由决策。

        Args:
            payload: TASK_CREATED payload (含 task_value / assignee_template)
            failed_count: 该任务累计失败次数 (R4 StormBreaker 检测, 0=首次)
        """
        template = payload.get("assignee_template", "coding")
        if template not in TEMPLATE_DEFAULT_TIER:
            template = "coding"


        if template == "main":
            return CostRoute(
                template=template, tier="pro", model=TIER_MODEL["pro"],
                verify=False, wait_reason=self._rate_limit_reason())

        # 档位解析优先级: cost_tier (MA9 planner 显式标注) > task_value > 模板默认
        tier = self._tier_for(payload, template)


        if failed_count >= 1 and tier == "flash":
            tier = "pro"

        value = (payload.get("task_value") or "").lower()
        verify = value in ("medium", "high", "debug", "critical") \
            or (payload.get("cost_tier") or "").lower() in ("medium", "high") \
            or failed_count >= 1
        return CostRoute(
            template=template,
            tier=tier,
            model=TIER_MODEL.get(tier, "deepseek-flash"),
            verify=verify,
            wait_reason=self._rate_limit_reason(),
        )

    def _tier_for(self, payload: dict, template: str) -> str:
        """档位解析: cost_tier (39 ) → task_value → 模板默认。"""
        cost_tier = (payload.get("cost_tier") or "").lower()
        if cost_tier == "high":
            return "pro"
        if cost_tier in ("low", "mechanical", "medium"):
            return "flash"
        value = (payload.get("task_value") or "").lower()
        if value in VALUE_TIERS:
            return VALUE_TIERS[value]
        return TEMPLATE_DEFAULT_TIER.get(template, "flash")

    # ── rate limit 感知 ──────────────────────────────────

    def record_rate_limit(self) -> None:
        """记录一次 429 (executor / provider 层上报)。"""
        now = time.time()
        self._rate_hits = [t for t in self._rate_hits if now - t < self._window]
        self._rate_hits.append(now)

    def _rate_limit_reason(self) -> str:
        now = time.time()
        self._rate_hits = [t for t in self._rate_hits if now - t < self._window]
        if len(self._rate_hits) >= self._threshold:
            return f"DeepSeek 429 频发 ({len(self._rate_hits)} 次/{self._window}s), 建议缓排"
        return ""

    # ── 调试 ────────────────────────────────────────────

    def status(self) -> dict:
        now = time.time()
        recent = [t for t in self._rate_hits if now - t < self._window]
        return {
            "rate_limit_hits": len(recent),
            "rate_limit_window_s": self._window,
            "rate_limit_threshold": self._threshold,
            "tiers": dict(VALUE_TIERS),
            "template_defaults": dict(TEMPLATE_DEFAULT_TIER),
        }
