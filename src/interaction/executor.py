"""Interaction Layer Tool 执行 (01_ARCHITECTURE )。

Agent API loop 产出 tool_calls → InteractionExecutor.execute(tool_call, caller_agent):

  ├─ 类型判定:
  │   ├─ 协作 Tool (delegate_task/report_result/request_manager/request_approval)
  │   │   → 格式化 StandardEvent → System Bus → 返回 ack
  │   ├─ 本地 Tool (shell/python/git/file_*)
  │   │   → CMD_SAFE 边界执行 (工具层已内置) → 返回 result
  │   └─ 外部 Tool (web_search/visual_analyze/codex_exec)
  │       → Provider 适配器 (ToolRegistry) → 返回 result
  ├─ 超时: 默认 120s, 可配 (spec.timeout_s / self.timeout_s)
  ├─ 并发 tool_calls: 顺序执行 (保守)
  └─ 错误: 返回结构化 error → API loop 继续 (不崩溃)
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from typing import Any, Callable

from src.tools.tool_spec import ToolResult

from .protocol import EventType, StandardEvent, to_bus_event

logger = logging.getLogger(__name__)



COLLAB_TOOL_ROLES: dict[str, set[str]] = {
    # main/planner/mem_mgr/research 可派发; coding/experiment/archiver/sub_research/评审 不能
    "delegate_task": {"main", "planner", "memory_manager", "research"},
    # 所有 agent 可汇报
    "report_result": {"main", "planner", "memory_manager", "research",
                      "coding", "experiment", "archiver", "sub_research"},

    "request_manager": {"main", "planner", "memory_manager", "research",
                        "coding", "experiment", "archiver", "sub_research"},

    "request_approval": {"main"},


    "report_memory": {"main", "planner", "memory_manager", "research",
                      "coding", "experiment", "archiver", "sub_research"},

    #   main 杀全部 / 管理层杀自己 spawn 的 worker / worker 不能 kill)
    "kill_agent": {"main", "planner", "memory_manager", "research"},
}

# 协作工具 JSON Schema (给 LLM 的 tool 定义, 供 Agent 主循环建 tools 列表)。
# 语义对应 OpenCode plugin 原协作工具 (delegate_task/report_result/request_manager/
# request_approval), 执行改走 executor → System Bus (v2.0)。
COLLAB_TOOL_SCHEMAS: dict[str, dict] = {

    #   输入一变 tools 全未命中 (每次 ~2K token)。长描述 (含 KB 编号) 对 LLM 价值低,
    #   精简后省 token 且 LLM 更聚焦。
    "delegate_task": {
        "name": "delegate_task",
        "description": "派发任务给子 agent, 附任务需求和验收标准。Manager 专用。",
        "parameters": {"type": "object", "properties": {
            "agent_id": {"type": "string", "description": "目标子 agent id"},
            "requirement": {"type": "string", "description": "任务需求 (要做什么)"},
            "accept": {"type": "array", "items": {"type": "string"},
                       "description": "验收标准, 可选"},
            "manager_id": {"type": "string", "description": "自己 agent id (delegator)"},
            "cost_tier": {"type": "string", "description": "价值档位 low/medium/high"},
        }, "required": ["agent_id", "requirement"]},
    },
    "report_result": {
        "name": "report_result",
        "description": "向直接 manager 汇报任务完成, 不越级。",
        "parameters": {"type": "object", "properties": {
            "agent_id": {"type": "string", "description": "自己 agent id (汇报者)"},
            "result_summary": {"type": "string", "description": "做了什么/结果"},
            "success": {"type": "boolean", "description": "是否成功, 默认 true"},
            "task_id": {"type": "string", "description": "被派的任务 id, 可选"},
        }, "required": ["agent_id", "result_summary"]},
    },
    "request_manager": {
        "name": "request_manager",
        "description": "向上级申请/上交无法处理的事项, 不要自行放弃。",
        "parameters": {"type": "object", "properties": {
            "requirement": {"type": "string", "description": "需要上级做什么/为何无法继续"},
            "agent_id": {"type": "string", "description": "自己 agent id (请求者)"},
        }, "required": ["requirement"]},
    },
    "request_approval": {
        "name": "request_approval",
        "description": "大任务计划请求人审批。main 专用。",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string", "description": "整体目标"},
        }, "required": ["goal"]},
    },
    "report_memory": {
        "name": "report_memory",
        "description": "主动向 memory manager 上报简短总结 (经验/踩坑/结论), 一句话即可。",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string",
                        "description": "简短总结, 一句话/几句 (不用写分类/评级)"},
            "context_hint": {"type": "string",
                             "description": "想补充的上下文, 可选"},
        }, "required": ["summary"]},
    },
    "kill_agent": {
        "name": "kill_agent",
        "description": "终止子 agent (真杀): 置 TERMINATED + 未完成任务标 killed。main 可终止任意; 管理层只能终止自己 spawn 的 worker。",
        "parameters": {"type": "object", "properties": {
            "agent_id": {"type": "string",
                         "description": "要终止的 agent id (或模板名, 单活跃实例时)"},
        }, "required": ["agent_id"]},
    },
}


def _parse_args(tool_call: dict) -> dict:
    """解析 tool_call arguments (DeepSeek API 可能是 JSON 字符串或 dict)。"""
    args = tool_call.get("arguments", {})
    if isinstance(args, str):
        try:
            return json.loads(args or "{}")
        except json.JSONDecodeError:
            return {"_raw": args}
    return dict(args or {})


def _caller_info(caller_agent: Any) -> tuple[str, str]:
    """从 caller_agent (AgentIdentity 或 dict) 提取 (id, role)。"""
    if caller_agent is None:
        return "main", "main"
    if isinstance(caller_agent, dict):
        return str(caller_agent.get("id", "main")), str(caller_agent.get("template_id", "main"))
    return getattr(caller_agent, "id", "main"), getattr(caller_agent, "template_id", "main")


class InteractionExecutor:
    """Tool 执行器 — 权限检查 + 三类路由 (协作/本地/外部) + 超时。

    Args:
        bus: System Event Bus (publish 协作事件)
        registry: Agent Registry (查 manager/模板, 供 delegate/report 权限校验)
        permissions: PermissionMatrix (can_direct_use, 默认新建)
        tool_registry: 工具注册表 (本地/外部工具, 默认 ToolRegistry)
        frontend: 前端桥 (可选) — 协作结果/工具结果可推 Event Stream
        timeout_s: 单工具超时兜底 (默认 120, 工具 spec.timeout_s 优先)
    """

    def __init__(self, bus: Any, registry: Any | None = None,
                 permissions: Any | None = None, tool_registry: Any | None = None,
                 frontend: Any | None = None, timeout_s: float = 120.0):
        self.bus = bus
        self.registry = registry
        if permissions is None:
            from src.agent.permissions import PermissionMatrix
            permissions = PermissionMatrix()
        self.permissions = permissions
        if tool_registry is None:
            from src.tools.base import ToolRegistry
            tool_registry = ToolRegistry
        self.tool_registry = tool_registry
        self.frontend = frontend
        self.timeout_s = timeout_s
        self._local = threading.local()  # 超时看门狗状态 (可选)
        self._caller_agent: Any | None = None  # I-5: 最近一次 execute 的 caller (项目继承白名单用)

    # ── 主入口 ─────────────────────────────────────────────

    def execute(self, tool_call: dict, caller_agent: Any) -> ToolResult:
        """执行一个 tool_call。任何异常 → 结构化 ToolResult.fail (不向上抛, API loop 继续)。"""
        name = str(tool_call.get("name", "")).strip()
        if not name:
            return ToolResult.fail("tool_call 缺 name")
        caller_id, caller_role = _caller_info(caller_agent)
        self._caller_agent = caller_agent  # I-5: 项目继承白名单需要 caller 的 project 字段
        args = _parse_args(tool_call)
        try:
            if name in COLLAB_TOOL_ROLES:
                return self._execute_collab(name, args, caller_id, caller_role)
            return self._execute_tool(name, args, caller_role)
        except Exception as exc:  # 任何错误 → 结构化 error, 不崩溃 loop
            logger.exception("tool %s 执行异常 (caller=%s)", name, caller_id)
            return ToolResult.fail(f"tool {name} 执行异常: {exc}")

    # ── 协作工具 → StandardEvent → System Bus ───────────────

    def _execute_collab(self, name: str, args: dict, caller_id: str, caller_role: str) -> ToolResult:

        if caller_role not in COLLAB_TOOL_ROLES.get(name, set()):
            return ToolResult.fail(
                f"权限拒绝: {caller_role} 无权使用协作工具 {name} (41 )")
        handler = getattr(self, f"_collab_{name}", None)
        if handler is None:
            return ToolResult.fail(f"协作工具 {name} 未实现")
        return handler(args, caller_id, caller_role)

    def _collab_delegate_task(self, args: dict, caller_id: str, caller_role: str) -> ToolResult:
        """delegate_task → 定向 agent_delegate (39  delegate)。

        args: {agent_id, requirement, accept?, manager_id?, cost_tier?}



          曾发布 payload.event_type="TASK_CREATED" + source=目标 agent + target=None:
          ① Scheduler (域类型 TASK_CREATED 消费者, runtime.py) 截胡 — 误判成
             "目标 agent 想 spawn 默认模板 coding" → 权限拒绝 → TASK_ESCALATED +
             ack-failed → 事件死亡, 目标 worker 从未收到任务;
          ② 广播 (target=None) → 所有 GroupBus 过滤器 (域类型不匹配) 也收不到。
          现改为 **协议类型 agent_delegate + target=目标 agent 定向路由**:
          ✅ 只有目标 worker 的 GroupBus (ev_types 含 agent_delegate) 收到;
          ✅ Scheduler 过滤器 {TASK_CREATED, REVIEW_REQUEST, AGENT_SLEEP} 不匹配 → 不截胡;

        """
        agent_id = str(args.get("agent_id", "")).strip()
        requirement = str(args.get("requirement", "")).strip()
        if not agent_id or not requirement:
            return ToolResult.fail("delegate_task 需 agent_id + requirement")
        delegator = str(args.get("manager_id") or caller_id)
        if self.registry is None:
            return ToolResult.fail("executor 未配置 registry, 无法校验 delegate 目标")
        target = self.registry.get(agent_id)
        if target is None:
            return ToolResult.fail(f"delegate 目标 agent 不存在: {agent_id}")

        #   manager_id — 曾任何 worker 传 manager_id="main" 即 delegator_ctrl="main"
        #   → can_control("main", 任意) → 冒充 main 跨 Group 派发任务 (权限提升)。
        #   caller_role 来自 agent 模板 (executor 侧查 registry), LLM 无法伪造。
        if caller_role == "main":
            delegator_ctrl = "main"   # main 实例 (main/main_1) 控制身份 = "main"
        elif delegator == caller_id:
            delegator_ctrl = caller_id  # 只能用自己的身份派发 (直接 manager)
        else:
            return ToolResult.fail(
                f"权限拒绝: {caller_id} 不能以 {delegator} 身份派发 (R8: manager_id 不可信)")


        if not self.permissions.can_control(delegator_ctrl, target):
            return ToolResult.fail(
                f"权限拒绝: {delegator} 不能跨 Group 直接指挥 {agent_id} "
                f"(仅直接 manager 可; 39  控制流不跨 Group)")
        # worker_type: 显式 body 或按目标模板推断 (分层 worker)
        worker_type = str(args.get("worker_type") or target.template_id or "coding")
        task_id = args.get("task_id") or f"{agent_id}-{datetime.now().strftime('%H%M%S')}"

        #   evt.type = 协议类型 "agent_delegate" → Scheduler 不消费, 目标 GroupBus 消费。
        #   content 供 _format_inputs 直读 ([任务派发] <requirement>)。

        #   曾无 project → worker 收到委派 _current_project 空 → 干活事件 proj=''
        #   → 前端按项目过滤 → worker 对话区看不到干活。
        caller_proj = ""
        try:
            caller_proj = getattr(self._caller_agent, "project", "") or ""
        except Exception:
            pass
        se = StandardEvent(
            source=caller_id, target=agent_id, type=EventType.agent_delegate, priority=3,
            payload={
                "content": requirement,
                "task_id": task_id,
                "agent_id": agent_id,
                "worker_type": worker_type,
                "title": requirement,
                "description": requirement,
                "accept": args.get("accept") or [],
                "collab_id": args.get("collab_id", ""),
                "cost_tier": args.get("cost_tier") or "",
            },
            project=caller_proj,
        )
        evt = self._publish(se, caller_id)
        self._push_frontend(se)
        return ToolResult.ok(
            {"ack": True, "event_id": evt.id, "task_id": task_id,
             "target": agent_id},
            tool="delegate_task")

    def _collab_report_memory(self, args: dict, caller_id: str, caller_role: str) -> ToolResult:
        """report_memory → MEMORY_SUMMARY ( b: agent 主动上报简短总结)。

        trigger="manual", 不带工作流区间 — Manager 从该 agent 水位续
        (防重复汇报 + 增量窗口: 只输入距离上次汇报到现在的工作流, 用户拍板)。
        """
        summary = str(args.get("summary") or "").strip()
        if not summary:
            return ToolResult.fail("report_memory 需 summary")
        payload: dict[str, Any] = {
            "event_type": "MEMORY_SUMMARY",
            "summary": summary,
            "trigger": "manual",
        }
        hint = str(args.get("context_hint") or "").strip()
        if hint:
            payload["context_hint"] = hint
        se = StandardEvent(source=caller_id, target=None, type=EventType.system_event,
                           priority=3, payload=payload)
        evt = self._publish(se, caller_id)
        return ToolResult.ok({"ack": True, "event_id": getattr(evt, "id", "")},
                             tool="report_memory")

    def _collab_report_result(self, args: dict, caller_id: str, caller_role: str) -> ToolResult:
        """report_result → TASK_PHASE_COMPLETE 定向直接 manager (39 c CM-1, 不越级)。

        args: {agent_id, result_summary, success?, task_id?}
        """
        agent_id = str(args.get("agent_id") or caller_id)
        if caller_id != agent_id and caller_id != "main":
            return ToolResult.fail(f"权限拒绝: {caller_id} 不能以 {agent_id} 身份汇报 (S8)")
        summary = str(args.get("result_summary", "")).strip() or "任务完成"
        manager_id = self._direct_manager(agent_id)
        task_id = str(args.get("task_id") or f"{agent_id}-{datetime.now().strftime('%H%M%S')}")
        success = bool(args.get("success", True))
        se = StandardEvent(
            source=agent_id, target=manager_id, type=EventType.agent_report, priority=2,
            payload={
                "event_type": "TASK_PHASE_COMPLETE",
                "task_id": task_id,
                "agent": agent_id,
                "phase": "task",
                "summary": summary,
                "result_summary": summary,
                "success": success,
            },
        )
        evt = self._publish(se, caller_id)
        self._append_inbox(manager_id, {
            "kind": "report", "from": agent_id, "task_id": task_id,
            "summary": summary[:500], "success": success,
            "ts": datetime.now().isoformat(timespec="seconds"),
        })
        self._push_frontend(se)
        return ToolResult.ok(
            {"ack": True, "event_id": evt.id, "target": manager_id},
            tool="report_result")

    def _collab_request_manager(self, args: dict, caller_id: str, caller_role: str) -> ToolResult:
        """request_manager → AGENT_FAILED (B 上交三件套, 24 ) 定向直接 manager。

        args: {requirement, agent_id?}
        """
        agent_id = str(args.get("agent_id") or caller_id)
        if caller_id != agent_id and caller_id != "main":
            return ToolResult.fail(f"权限拒绝: {caller_id} 不能以 {agent_id} 身份上交 (S8)")
        requirement = str(args.get("requirement", "")).strip() or "请求上级协助"
        manager_id = self._direct_manager(agent_id)
        task_id = str(args.get("task_id") or f"{agent_id}-{datetime.now().strftime('%H%M%S')}")
        se = StandardEvent(
            source=agent_id, target=manager_id, type=EventType.system_event, priority=5,
            payload={
                "event_type": "AGENT_FAILED",
                "task_id": task_id,
                "agent": agent_id,
                "failure_summary": f"[上报] {requirement}",
                "reflection": "request_manager: 超权限/需要协助，上交上级决策",
                "confidence": 0.0,
                "attempts": 1,
                "collab_id": args.get("collab_id", ""),
            },
        )
        evt = self._publish(se, caller_id)
        self._append_inbox(manager_id, {
            "kind": "escalate", "from": agent_id, "task_id": task_id,
            "requirement": requirement[:500],
            "ts": datetime.now().isoformat(timespec="seconds"),
        })
        self._push_frontend(se)
        return ToolResult.ok(
            {"ack": True, "event_id": evt.id, "target": manager_id},
            tool="request_manager")

    def _collab_request_approval(self, args: dict, caller_id: str, caller_role: str) -> ToolResult:
        """request_approval → COLLAB_STARTED (39  阶段0/1, capability=planning)。


        """
        goal = str(args.get("goal", "")).strip()
        if not goal:
            return ToolResult.fail("request_approval 需 goal")
        # collab_id: 用非 c_NNN 格式 (c_ 前缀 + 毫秒) — 编排器顺序号 c_001 用 glob 扫描,
        #   本路径生成的 id 不参与其顺序分配, 避免与编排器 start_collab 的 c_NNN 冲突。
        collab_id = (args.get("collab_id")
                     or f"c_a{datetime.now().strftime('%H%M%S%f')}")
        se = StandardEvent(
            source=caller_id, target=None, type=EventType.approval, priority=4,
            payload={
                "event_type": "COLLAB_STARTED",
                "collab_id": collab_id,
                "goal": goal,
                "project": args.get("project", ""),
                "budget_estimate": args.get("budget_estimate") or 0,
                "origin": args.get("origin", "agent"),
                "title": args.get("title", ""),
            },
        )
        evt = self._publish(se, caller_id)
        self._push_frontend(se)
        return ToolResult.ok(
            {"ack": True, "event_id": evt.id, "collab_id": collab_id,
             "note": "已发起协作: planner 分解 → 人确认"},
            tool="request_approval")

    def _collab_kill_agent(self, args: dict, caller_id: str, caller_role: str) -> ToolResult:
        """C14 (2026-08-12): 终止子 agent — TERMINATED + 协作标记 killed (39 b / K-1)。

        与 HTTP POST /api/agent/<id>/terminate 同逻辑:
          - K-1 权限: main 角色可终止任意; 其余只能终止自己 spawn 的 worker
          - 真杀执行 (取消线程/Codex 进程) 由 daemon cancel_terminated 兜底
            (executor._run 执行前也检查 TERMINATED 直接跳过) — 工具只负责状态+协作标记。
        调用者身份来自 executor 侧 caller_agent (模板解析), LLM 无法伪造。
        """
        target = str(args.get("agent_id") or "").strip()
        if not target:
            return ToolResult.fail("kill_agent 需 agent_id (要终止谁?)")
        if self.registry is None:
            from src.server.api_server import get_agent_registry
            self.registry = get_agent_registry()
        agent = self.registry.get(target)
        if agent is None:
            # 支持模板名 → 活跃实例 (仿 AgentSleepTool S6 解析, 防 LLM 只知模板名)
            candidates = [a for a in self.registry.list_agents()
                          if getattr(a, "template_id", "") == target
                          and getattr(getattr(a, "status", ""), "value", None)
                          not in ("terminated",)]
            if len(candidates) == 1:
                agent = candidates[0]
            elif len(candidates) > 1:
                ids = ", ".join(a.id for a in candidates[:3])
                return ToolResult.fail(
                    f"模板 {target} 有多个活跃实例 ({ids}...), 请传实例 id")
        if agent is None:
            return ToolResult.fail(f"agent 不存在: {target}")
        target_id = getattr(agent, "id", None) or target
        # K-1 权限: main 角色全部 / 其余只能杀自己 spawn 的 worker
        if caller_role != "main" and getattr(agent, "manager_id", "") != caller_id:
            return ToolResult.fail(
                f"权限拒绝: {caller_id} 只能终止自己 spawn 的 agent (K-1 按层级)")
        # 状态 TERMINATED (真杀由 daemon cancel_terminated 兜底)
        try:
            from src.agent.models import AgentStatus
            self.registry.transition(target_id, AgentStatus.TERMINATED)
        except ValueError:
            pass  # 已终止等
        # K-3 协作影响: 未完成任务标 failed (reason=killed) → 依赖断裂
        try:
            _cp = self.registry.load_checkpoint(target_id) or {}
            _ts = _cp.get("task_state") or {}
            task_id = str(_ts.get("task_id") or f"{target_id}-killed")
            k_collab_id = str(_ts.get("collab_id") or "")
        except Exception:
            task_id = f"{target_id}-killed"
            k_collab_id = ""
        se = StandardEvent(
            source=target_id, target="main", type=EventType.system_event, priority=2,
            payload={"event_type": "TASK_PHASE_COMPLETE",
                     "task_id": task_id, "agent": target_id, "phase": "done",
                     "summary": "agent 被终止 (killed)", "success": False,
                     "reason": "killed", "collab_id": k_collab_id})
        try:
            self._publish(se, caller_id)
        except Exception:
            pass
        return ToolResult.ok({"ack": True, "agent_id": target_id,
                              "status": "terminated"}, tool="kill_agent")

    # ── 本地/外部工具 → ToolRegistry (CMD_SAFE 已在工具层) ──

    def _execute_tool(self, name: str, args: dict, caller_role: str) -> ToolResult:

        #   (memory_read 读自己项目的 memory; 来自 executor 侧 caller_agent, LLM 不可伪造)
        args = dict(args)
        args["_project"] = (getattr(self._caller_agent, "project", "") or "")

        if not self.permissions.can_direct_use(caller_role, name):
            return ToolResult.fail(
                f"权限拒绝: {caller_role} 无权直接使用工具 {name} (39  白名单)")

        #   agent→项目绑定经 caller_agent.project; 空=框架级 agent 不启用(保留全量访问)。
        scope_err = self._check_project_scope(name, args)
        if scope_err:
            return ToolResult.fail(scope_err)
        # spec 超时优先, 否则默认
        tool = self.tool_registry.get(name) if hasattr(self.tool_registry, "get") else None
        timeout_s = self.timeout_s
        if tool is not None and getattr(tool, "spec", None) is not None and tool.spec.timeout_s:
            timeout_s = float(tool.spec.timeout_s)
        result = self._run_with_timeout(name, args, timeout_s)
        if result is not None and result.success and self.frontend is not None:
            self._push_frontend(StandardEvent(
                source="system", target=None, type=EventType.tool_result, priority=2,
                payload={"tool": name, "output": result.output, "success": True}))
        return result or ToolResult.fail(f"tool {name} 无结果")

    def _check_project_scope(self, name: str, args: dict) -> str | None:
        """I-5 (44 /): 项目继承路径校验 — 越界返回错误串, 通过返回 None。

        - 只读工具 (file_read/file_tree/code_search): path ∈ 可读根 (子项目根 + 父链根)

        - agent 无 project 绑定 (框架级) → 不启用白名单 (None)
        - 项目未纳入 (ingested.jsonl 无记录) → 不启用白名单 (容错: 环境未配置时行为不变)
        """
        project = getattr(self._caller_agent, "project", "") if self._caller_agent is not None else ""
        if not project:
            return None
        path = str(args.get("path") or "").strip()
        if not path:
            return None  # 无路径参数的工具调用不拦截 (由工具自身校验)
        try:
            from src.tools.project_scope import readable_roots, own_root, is_within
        except Exception:
            return None  # project_scope 不可用 → 不拦截 (降级为无白名单)
        if name == "file_write":
            own = own_root(project)
            if own and not is_within(path, [own]):
                return (f"权限拒绝: 项目 {project} 不能写父目录 (44  写仅限子项目自身)。"
                        f"path={path} 不在可写根 {own} 内")
            return None
        if name in ("file_read", "file_tree", "code_search"):
            roots = readable_roots(project)
            if roots and not is_within(path, roots):
                return (f"权限拒绝: 项目 {project} 只读可访问自身+父项目根 (44 /)。"
                        f"path={path} 不在可读根 {roots} 内")
            return None
        return None

    def _run_with_timeout(self, name: str, args: dict, timeout_s: float) -> ToolResult | None:
        """顺序执行 + 超时看门狗 (保守单线程; 工具自身已处理 CMD_SAFE 边界)。

        M3 (2026-08-06): 超时后线程继续执行 (Python 无强制终止), 记录 warning
        帮助发现孤儿线程 — 长任务失败后可能仍持续运行 + 重试导致重复执行。
        """
        result: dict[str, Any] = {}

        def _run() -> None:
            result["r"] = self.tool_registry.execute(name, **args)

        th = threading.Thread(target=_run, daemon=True, name=f"tool-{name}")
        th.start()
        th.join(timeout=timeout_s)
        if th.is_alive():
            logger.warning(
                "M3: tool %s 超时 (> %.0fs) — 线程仍运行中 (孤儿, Python 不可取消)。"
                "重试可能重复执行。args keys=%s", name, timeout_s, list(args.keys())[:5])
            return ToolResult.fail(f"tool {name} 超时 (> {timeout_s}s)", tool=name)
        return result.get("r")

    # ── 内部工具 ───────────────────────────────────────────

    def _publish(self, se: StandardEvent, caller_id: str = "") -> Any:
        """StandardEvent → System Bus (bus 可能支持 publish_standard, 否则转域事件 publish)。


        (project 过滤) 收不到。继承链: ① se 已显式带 project → 用之
        ② caller 带 project → 用之 (项目 main 委派/审批) ③ target 是项目 agent →
        用之 (全局 worker 汇报项目 main — 事件归发起任务的上下文)。
        """
        if not getattr(se, "project", ""):
            proj = self._caller_project(caller_id)
            if not proj:
                proj = self._target_project(se)
            if proj:
                se.project = proj
        if hasattr(self.bus, "publish_standard"):
            return self.bus.publish_standard(se)
        return self.bus.publish(to_bus_event(se))

    def _caller_project(self, caller_id: str) -> str:
        """: caller agent 的 project — 项目隔离事件的 project 继承源。"""
        if self.registry is None or not caller_id:
            return ""
        try:
            ag = self.registry.get(caller_id)
            if ag is not None:
                return getattr(ag, "project", "") or ""
        except Exception:
            pass
        return ""

    def _target_project(self, se: StandardEvent) -> str:
        """: 事件 target (agent id) 的 project — 全局 worker 汇报项目 main 时,
        caller 无 project 但 target 是项目 agent → 事件归该项目的上下文。"""
        if self.registry is None:
            return ""
        target = getattr(se, "target", "") or ""
        if not target or target in ("main", "human"):
            return ""
        try:
            ag = self.registry.get(target)
            if ag is not None:
                return getattr(ag, "project", "") or ""
        except Exception:
            pass
        return ""

    def _push_frontend(self, se: StandardEvent) -> None:
        if self.frontend is not None and hasattr(self.frontend, "push"):
            try:
                self.frontend.push(se)
            except Exception:
                pass

    def _direct_manager(self, agent_id: str) -> str:
        """直接 manager (39 c CM-1: 不靠 body, 从 registry 查)。"""
        if self.registry is not None:
            try:
                ag = self.registry.get(agent_id)
                if ag is not None and ag.manager_id:
                    return ag.manager_id
            except Exception:
                pass
        return "main"

    @staticmethod
    def _append_inbox(manager_id: str, entry: dict) -> None:
        try:
            from src.agent.inbox import append_report
            append_report(manager_id, entry)
        except Exception:
            pass
