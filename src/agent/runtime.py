"""


对应 21_AGENT_RUNTIME.md:





  25 Timer:        AGENT_SLEEP（bus 定时可见）→ 到点 Scheduler 发 WAKE（携带 check_cmd）
  23 评审:         REVIEW_REQUEST → 评审小组 → REVIEW_RESULT

v2.0 定位 (2026-08-06): Scheduler 事件循环由 daemon 线程循环驱动 (EventBusDaemon._tick
每轮 step() + 各写锁 pipeline drain)；OpenCode 对话层已弃用，不再有 "session.idle 触发 step"

"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .models import AgentPool, AgentStatus
from .registry import AgentRegistry
from .review import ReviewPanel
from .cost_router import CostRouter
from ..events.sqlite_bus import IEventBus
from ..events.types import Event, make_event


class AgentRuntime:
    """Scheduler — 事件驱动调度器。

    Args:
        bus: 事件总线（SQLiteEventBus）
        registry: Agent Registry v1.0
        review_panel: 评审小组（默认新建）
        consumer_id: 本 scheduler 的消费者身份（默认 "scheduler"）
        executor: 外部 agent 任务执行器（可选）。None = 原行为（spawn 后仅置
            READY，不真正执行）；提供时 spawn 后把任务提交给外部 agent 干活
            （worker/task_executor.py 执行回路补齐）。

    """

    def __init__(self, bus: IEventBus, registry: AgentRegistry,
                 review_panel: ReviewPanel | None = None,
                 consumer_id: str = "scheduler",
                 executor: Any | None = None,
                 cost_router: CostRouter | None = None,
                 permissions: Any | None = None):
        self.bus = bus
        self.registry = registry
        self.review_panel = review_panel or ReviewPanel(registry, bus)
        self.consumer_id = consumer_id
        self.executor = executor
        self.cost_router = cost_router or CostRouter()

        from .permissions import PermissionMatrix
        self.permissions = permissions or PermissionMatrix()

        # S4 (2026-08-05): 线程池 2→3 — 多一个评审并发, 减少排队
        from concurrent.futures import ThreadPoolExecutor
        self._review_pool = ThreadPoolExecutor(max_workers=3,
                                               thread_name_prefix="review")

    # ── 事件循环 ──────────────────────────────────────────

    def step(self, limit: int = 10) -> int:
        """消费一批 scheduler 负责的事件并处理，返回处理数。daemon 循环里反复调用。


           daemon 整进程宕机 (c_005 协作执行阶段实测: TASK_CREATED 消费后全部游标卡死)。
           现在: 单事件异常只 ack-failed + 记日志, daemon 继续处理后续事件。
        """
        import logging
        log = logging.getLogger("runtime")
        events = self.bus.consume(self.consumer_id,
                                  capabilities=self._scheduler_capabilities(),
                                  event_types={"TASK_CREATED", "REVIEW_REQUEST", "AGENT_SLEEP"},
                                  limit=limit)
        handled = 0
        for evt in events:
            try:
                handled += self._dispatch(evt)
            except Exception as exc:
                log.exception("事件处理异常 (type=%s id=%s): %s — 单事件失败不影响 daemon",
                              evt.type, evt.id, exc)
                try:
                    self.bus.ack(self.consumer_id, evt.id, failed=True)
                except Exception:
                    pass
        self.sync_management_idle()
        return handled

    def sync_management_idle(self) -> int:
        """42 P2-13 (39 ): 管理层活跃期绑定 — spawn 的 worker 全灭 → 空闲态 (WAITING)。

        非 terminated: 管理层是长期身份, worker 全灭只是"空闲", 不是死亡。
        状态: READY(有活跃 worker) ↔ WAITING(全灭空闲)。
        """
        synced = 0

        #   → WORKER 池。按模板扫描 (不按 pool), research 也参与活跃期绑定。
        management = [a for a in self.registry.list_agents()
                      if a.template_id in ("planner", "memory_manager", "research")
                      and a.status in (AgentStatus.READY, AgentStatus.WAITING)]
        for mgr in management:
            children = [a for a in self.registry.list_agents()
                        if a.manager_id == mgr.id and a.pool == AgentPool.WORKER]
            has_active = any(a.status in (AgentStatus.READY, AgentStatus.RUNNING, AgentStatus.WAITING)
                             for a in children)
            try:
                if not has_active and mgr.status == AgentStatus.READY:
                    self.registry.transition(mgr.id, AgentStatus.WAITING)
                    synced += 1
                elif has_active and mgr.status == AgentStatus.WAITING:
                    self.registry.transition(mgr.id, AgentStatus.READY)
                    synced += 1
            except ValueError:
                pass
        return synced

    def _scheduler_capabilities(self) -> set[str]:
        """scheduler 自己拥有的能力 — 只消费 scheduler 职责内的事件。

        注意: 绝不把 agent 的 capabilities 并入（否则会"偷走"本应路由给
        capable agent 的 capability 事件，如 TRAIN_COMPLETE → experiment_agent）。
        capability 事件由 capable agent 的消费端直接订阅（bus 按 capability 过滤）。
        """
        return {"scheduler", "review", "coordinate", "decision", "planning"}

    def _dispatch(self, evt: Event) -> int:
        """按事件类型分发。返回 1 处理成功（并 ack），0 未处理（留给其他消费者）。"""
        if evt.type == "REVIEW_REQUEST":
            return self._handle_review(evt)
        if evt.type == "AGENT_SLEEP":
            return self._handle_sleep(evt)
        if evt.type == "TASK_CREATED":
            return self._handle_task_created(evt)
        # capability 事件 (TRAIN_COMPLETE 等) 不归 scheduler — 由 capable agent 直接订阅
        return 0  # 其他广播（MEMORY_SUMMARY 等）→ 留给对应消费者

    # ── 事件处理 ──────────────────────────────────────────

    def _handle_review(self, evt: Event) -> int:
        """REVIEW_REQUEST → 评审小组三轮流程 → REVIEW_RESULT (23 )。


        改为: 立即 ack + 后台线程跑 run_panel (REVIEW_RESULT 由 panel 内部发布)。
        """
        try:
            self._review_pool.submit(self.review_panel.run_panel, evt)
            self.bus.ack(self.consumer_id, evt.id)
            return 1
        except Exception:
            self.bus.ack(self.consumer_id, evt.id, failed=True)
            return 0

    def _handle_sleep(self, evt: Event) -> int:
        """AGENT_SLEEP 到点可见（bus wake_at 门）→ 发 WAKE 给休眠 agent (25 )。


        """
        payload = evt.payload
        agent_name = payload.get("agent", "")
        if not agent_name:
            self.bus.ack(self.consumer_id, evt.id, failed=True)
            return 0
        self.bus.publish(make_event(
            "WAKE",
            source=self.consumer_id,
            target=agent_name,  # 直连休眠 agent
            priority=4,
            payload={
                "agent": agent_name,
                "check_cmd": payload.get("check_cmd", ""),
                "reason": payload.get("reason", ""),
                "sleep_event_id": evt.id,
            },
        ))

        agent = self.registry.get(agent_name)
        if agent is not None and agent.status == AgentStatus.WAITING:
            try:
                self.registry.transition(agent_name, AgentStatus.READY)
            except ValueError:
                pass
        self.bus.ack(self.consumer_id, evt.id)
        return 1

    def _handle_task_created(self, evt: Event) -> int:
        """TASK_CREATED → spawn 一个 worker 执行 (21  Q3: 一个 Agent 一次一个任务)。

        分层 worker 按事件 payload 的 assignee_template 选模板 (coding/research/experiment)，
        挂到发起 agent (source) 名下 — 回退 coding/main (原行为)。


        把 model + verify 标志注入 payload 传给 executor（model_hint 参与真实选模型,
        38 审计 #5 修复）。
        """
        payload = dict(evt.payload)  # 复制 — 注入路由字段不污染原事件
        task_id = payload.get("task_id", "t")


        # 归一化成 coding — 只可用于取模型档位，不能用于权限校验/spawn）
        template = str(payload.get("assignee_template", "coding"))


        failed_count = payload.get("failed_count", 0) or 0
        route = self.cost_router.route(payload, failed_count=failed_count)
        payload["model"] = route.model
        payload["cost_tier"] = route.tier
        payload["verify"] = route.verify
        if route.wait_reason:
            payload["wait_reason"] = route.wait_reason

        manager_id = payload.get("agent_id") or payload.get("source") or "main"


        # 用原始 payload (注入的 model/verify/wait_reason 会让 make_event 校验失败),
        # wake_at=now+10s → 10s 后事件才可见 → 被重新消费。
        # 42 P5-12 (2026-08-04): 重投加次数上限 (默认 3) — 曾无限重投 (429 持续时
        #   每 10s 一次永不到达, 事件库堆积)。超上限 → 放弃 + ack(failed) 留审计。
        if route.wait_reason:
            from datetime import datetime, timedelta
            requeues = int(payload.get("requeue_count", 0) or 0) + 1
            max_requeues = int(getattr(self.cost_router, "max_requeues", 3) or 3)
            if requeues > max_requeues:
                self.bus.ack(self.consumer_id, evt.id, failed=True)
                return 0
            requeue_payload = dict(evt.payload)
            requeue_payload["requeue_count"] = requeues
            wake_at = (datetime.now() + timedelta(seconds=10)).isoformat(timespec="seconds")
            self.bus.publish(make_event(
                "TASK_CREATED", source=evt.source, priority=4,
                wake_at=wake_at, payload=requeue_payload))
            self.bus.ack(self.consumer_id, evt.id)  # 原事件完成, 重投件排入队列
            return 1


        # 超权限需求回传 main。main 例外（根持全部可委托）；未注册模板拒绝。
        if template not in self.registry.templates:
            self.bus.ack(self.consumer_id, evt.id, failed=True)
            return 0
        manager = self.registry.get(manager_id)
        manager_role = manager.template_id if manager is not None else "main"
        if not self.permissions.can_spawn(manager_role, template):

            #     TASK_ESCALATED 记录在案, main 可兜底 spawn 或仲裁。
            self.bus.publish(make_event(
                "TASK_ESCALATED",
                source=manager_id,
                priority=5,
                payload={
                    "task_id": task_id,
                    "from_agent": manager_id,
                    "template": template,
                    "reason": f"{manager_role} 无权 spawn {template} (委托子集)",
                    "title": payload.get("title", ""),
                    "description": payload.get("description", ""),
                    "collab_id": payload.get("collab_id", ""),
                },
            ))
            self.bus.ack(self.consumer_id, evt.id, failed=True)
            return 0

        low_tier = (payload.get("cost_tier") or "").lower() == "low"

        #   ① agent 驱动路径 — spawn_worker 工具创建的 worker X, delegate_task X 应让 X 跑任务,
        #      不新建 Y 空转 X (修 X 空转 bug)。
        #   ② 42 P5-21 (2026-08-04): collab 路径 (manager_id="main") — 曾只检查
        #      registry.get("main") → main_1(STATIC_CORE) → 复用恒失败 → 每次任务
        #      spawn_worker 新建 coding_N → registry 无限膨胀 (~40 个 READY coding worker)。
        #      改为: 在 manager 名下找同模板的空闲 READY worker 复用, 抢占置 RUNNING 防同批重复复用。
        worker = None
        manager_agent = self.registry.get(manager_id)
        if (manager_agent is not None
                and manager_agent.pool == AgentPool.WORKER
                and manager_agent.status == AgentStatus.READY
                and manager_agent.template_id == template):
            worker = manager_agent  # 调用方自己是空闲对口 worker → 自己跑
        elif not low_tier:
            for cand in self.registry.list_agents():
                if (cand.template_id == template
                        and cand.pool == AgentPool.WORKER
                        and cand.status == AgentStatus.READY
                        and cand.manager_id == manager_id):
                    worker = cand
                    break
            if worker is not None:
                try:
                    self.registry.transition(worker.id, AgentStatus.RUNNING)  # 抢占
                except ValueError:
                    pass
        if worker is None:
            if low_tier:

                try:
                    worker = self.registry.spawn_temporary(
                        template, name=f"tool-{task_id}", manager_id=manager_id)
                    self.registry.transition(worker.id, AgentStatus.READY)
                except (KeyError, ValueError) as exc:
                    self.bus.ack(self.consumer_id, evt.id, failed=True)
                    return 0
            else:
                try:
                    worker = self.registry.spawn_worker(
                        template, name=f"task-{task_id}", manager_id=manager_id)
                    self.registry.transition(worker.id, AgentStatus.READY)
                except (KeyError, ValueError) as exc:
                    self.bus.ack(self.consumer_id, evt.id, failed=True)
                    return 0
        # 执行回路补齐: 配置了外部 executor → 把任务真正交给外部 agent 干活
        # （异步，不阻塞 daemon 事件循环; 失败/成功回写见 task_executor.py）
        if self.executor is not None:
            self.executor.submit(worker, payload, self.registry, self.bus)
        self.bus.ack(self.consumer_id, evt.id)
        return 1

    def _route_capability_event(self, evt: Event) -> int:
        """capability 事件 → Registry 解析匹配 agent（Visibility Policy 过滤）。

        匹配到就 ack（事件已投递渠道由 capable agent 的消费者消费）；
        没匹配到则留给未来具备能力的 agent（不 ack）。
        """
        eligible = self.registry.resolve_capability(evt.capability, viewer_id=self.consumer_id)
        if not eligible:
            return 0
        # 直接投递由 capable agent 的消费端处理；scheduler 这里只做可见性登记
        self.bus.ack(self.consumer_id, evt.id)
        return 1



    def build_resume_context(self, agent_id: str,
                             memory_level1_keys: list[str] | None = None) -> dict[str, Any]:
        """构建唤醒/恢复 context — 21  Q1 恢复协议。

        恢复 ≠ 重放旧对话（铁律 2: 对话 append-only）。新建干净 context:
            [固定] Agent system prompt（Registry template）
            [固定] Level 0 项目概览 + 按 key 检索的 Level 1
            [追加] checkpoint 摘要作为第一条消息 + 待投递 WAKE 事件信封
        """
        agent = self.registry.get(agent_id)
        if agent is None:
            raise KeyError(f"agent 不存在: {agent_id}")
        tpl = self.registry.templates.get(agent.template_id)
        checkpoint = self.registry.load_checkpoint(agent_id)
        level1_keys = memory_level1_keys or (checkpoint or {}).get("memory_retrieval_keys", [])

        wake_events = self.bus.peek(agent_id, capabilities=set(agent.capabilities))
        wake_envelope = [e.to_envelope() for e in wake_events if e.type == "WAKE"]

        return {
            "agent_id": agent_id,
            "system_prompt_ref": tpl.system_prompt_ref if tpl else "",
            "memory_load": {"level0": True, "level1_keys": level1_keys},
            "checkpoint_summary": checkpoint,      # 第一条消息注入（可变部分放最后）
            "wake_events": wake_envelope,          # 追加: 事件信封（唯一变的部分）
            "status_before_sleep": agent.status.value,
        }

    # ── Agent 生命周期辅助 ────────────────────────────────

    def sleep_agent(self, agent_id: str, duration_s: int, reason: str,
                    check_cmd: str, wait_event: str | None = None) -> Event:
        """Agent sleep 原语 (25 ): 状态→waiting + 登记 AGENT_SLEEP 到总线。

        Agent 侧调用（runtime/plugin tool 的 agent_sleep）:
          1. running → waiting（wake_at = now + duration）
          2. 登记 AGENT_SLEEP（check_cmd 一并写入，供 WAKE 携带）
        """
        agent = self.registry.get(agent_id)
        if agent is None:
            raise KeyError(f"agent 不存在: {agent_id}")
        wake_at = (datetime.now() + timedelta(seconds=duration_s)).isoformat(timespec="seconds")
        self.registry.transition(agent_id, AgentStatus.WAITING,
                                 wake_at=wake_at)
        payload: dict[str, Any] = {
            "agent": agent_id,
            "reason": reason,
            "check_cmd": check_cmd,
            "duration_s": duration_s,
        }
        if wait_event:
            payload["wait_event"] = wait_event
        sleep_evt = self.bus.publish(make_event(
            "AGENT_SLEEP",
            source=agent_id,
            priority=2,
            wake_at=wake_at,
            payload=payload,
        ))

        self.registry.set_timer(agent_id, wake_at, sleep_evt.id)
        return sleep_evt
