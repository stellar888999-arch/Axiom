"""Agent 主循环 (N4) — daemon 线程池中一条独立线程 (01_ARCHITECTURE  L1 + )。

主循环:
    while agent.alive:
        inputs = group_bus.drain(agent.group_id)
        if empty: sleep(cooldown); continue
        context = build(system_prompt + memory_injection + history + inputs)
        stop_signal = threading.Event()  # 高优先级输入中断当前推理
        result = interaction_loop.run(context, agent, tools)
        # output: reply to human / emit to bus
        group_bus.ack_all(inputs)       # at-least-once: 处理完这批才 ack
        checkpoint.save()

⚠️ 高优先级抢占 (priority >= 3 输入 → 设 stop_signal 中断当前推理) = 后续增强,
   本骨架提供 stop_signal 机制 (外部可 set), Group Bus 自动抢占留给线程池调度优化 (P3 N17)。
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.agent.api_loop import resolve_model
from src.interaction.executor import COLLAB_TOOL_ROLES, COLLAB_TOOL_SCHEMAS
from src.interaction.protocol import EventType, StandardEvent
from src.model_adapter.base import ModelMessage

logger = logging.getLogger(__name__)


#   各模板的外部检索能力 — main 看到 research=[论文/网络] 就知道委派, 不说"没工具"
_TEMPLATE_CAPS = {
    "main": "协调/派发",
    "planner": "任务分解",
    "memory_manager": "记忆沉淀",
    "research": "论文/网络搜索",
    "coding": "代码/shell",
    "experiment": "GPU/实验",
    "archiver": "归档",
    "sub_research": "局部调研",
    "reviewer": "评审",
}


class AgentLoop:
    """Agent 主循环 — 每 Agent 一条独立线程 (Group Manager 用)。

    Args:
        agent: AgentIdentity 或 dict (需 id/template_id/manager_id/model_hint)
        group_bus: 该 Agent 所在 Group 的 Bus (Manager 唯一消费者)
        interaction_loop: InteractionLoop (N1, API Tool-Call Loop 驱动)
        registry: Agent Registry (模板/checkpoint/状态迁移)
        system_bus: L3 System Bus (agent 输出带 target 时 emit)
        permissions: PermissionMatrix (工具白名单过滤, 默认新建)
        frontend: EventStreamHub (回复人, 可选)

        stop_event: threading.Event — set() 后主循环退出 (daemon 停 agent)
    """


    #   任务输出先累积, 到"大任务边界"才合并为一条 MEMORY_SUMMARY:
    #   - 空闲边界: 距最后任务输入 ≥ SUMMARY_FLUSH_IDLE_S (需求周期结束,
    #     用户连发消息/子任务链 = 一个大任务 → 合并一条)
    #   - 上限兜底: 累积 ≥ SUMMARY_FLUSH_MAX 条强制 flush (防持续活跃永不汇报)
    #   - compact 边界: 上下文压缩时 force flush (压缩前固话已完成经验)
    SUMMARY_FLUSH_IDLE_S: float = 60.0
    SUMMARY_FLUSH_MAX: int = 8

    def __init__(self, agent: Any, group_bus: Any, interaction_loop: Any,
                 registry: Any, system_bus: Any,
                 permissions: Any | None = None, frontend: Any | None = None,
                 cooldown: float = 1.0, stop_event: threading.Event | None = None,
                 session_dir: str | Path | None = None):
        self.agent = agent
        self.group_bus = group_bus
        self.interaction_loop = interaction_loop
        self.registry = registry
        self.system_bus = system_bus
        if permissions is None:
            from src.agent.permissions import PermissionMatrix
            permissions = PermissionMatrix()
        self.permissions = permissions
        self.frontend = frontend
        self.cooldown = cooldown
        self.stop_event = stop_event or threading.Event()
        self._agent_id = agent.id if hasattr(agent, "id") else agent.get("id", "")

        #   回复/事件发布时继承 (对话按项目过滤)
        self._current_project: str = ""
        self._role = (agent.template_id if hasattr(agent, "template_id")
                      else agent.get("template_id", "main"))
        self._model_hint = (agent.model_hint if hasattr(agent, "model_hint")
                            else agent.get("model_hint", "flash"))

        self._model = resolve_model(self._model_hint)

        #   自动 MEMORY_SUMMARY 的 workflow_to_seq (Manager 从上次水位续 = 增量窗口)
        self._last_seq = 0

        #   每 agent 一个持久消息列表 (原样, append-only, 原子快照) — 替代
        #   事件库查询重组历史 (二手转述 LLM 不信任 → 重读文档; 真实干活
        #   命中率 62-79% → session 原样字节稳定 → 99%+)。
        try:
            from src.agent.session import AgentSession
            if session_dir is None:
                from src.paths import PROJECT_ROOT
                session_dir = PROJECT_ROOT / "state" / "sessions"
            self._session = AgentSession(self._agent_id, session_dir)
        except Exception:
            self._session = None
        self._session_pre_len: int = 0

        #   换配置即改写第 2 条 system 消息 → 全 agent 前缀缓存 miss (每轮 ~2-3K
        #   token 全价)。现按 (id, 模板, 项目, model_hint, 归属) 稳定键做缓存,
        #   事实未变则复用上次文本 — system 前缀稳定, 缓存命中。
        self._dir_cache_key: tuple | None = None
        self._dir_cache_text: str = ""

        #   同步跑会阻塞 agent loop (DeepSeek 慢时下一轮消息要等总结做完 ~60s)。
        #   FIFO 队列保序 (乱序会被 memory 水位当重复跳过 → 丢记忆)。daemon=True,
        #   stop_event 置位即退出; 引擎缺失/失败 → 静默跳过 (与旧行为一致)。
        self._summary_queue: "queue.Queue[tuple]" = queue.Queue()
        self._summary_thread = threading.Thread(
            target=self._summary_loop, daemon=True,
            name=f"auto-summary-{self._agent_id}")
        self._summary_thread.start()

        #   project → [(final_text, last_seq)] 累积 (不立即汇报), 空闲/
        #   超限/compact 时 _maybe_flush_summary 合并为一条入队 (异步总结不变)。
        self._summary_pending: dict[str, list[tuple[str, int]]] = {}
        self._last_task_ts: float = 0.0

    # ── 线程入口 ──────────────────────────────────────────

    def run(self) -> int:
        """主循环 (daemon 线程池调用)。返回累计处理输入数。"""
        total = 0
        while not self.stop_event.is_set():
            try:
                handled = self.run_once()
            except Exception:
                logger.exception("agent %s 主循环单轮异常", self._agent_id)
                handled = 0
            total += handled
            if handled == 0:
                self.stop_event.wait(self.cooldown)  # 空闲轮询 (软件层 timer)
        return total

    def run_once(self) -> int:
        """单轮: drain → abort 优先处理 → build context → API loop → output → ack → checkpoint。


          - drain 一批事件, 扫描其中的 abort → preempt() 设红灯, ack 掉 abort 事件本身
          - 同批剩余事件 (含纠正指令) 正常处理 — 彼时 stop_signal 已 clear, 绿灯通行
          - InteractionLoop.run() 每轮开头检查 stop_signal → 红灯停 / 绿灯继续
        """
        # ── drain GroupBus ──
        inputs = self.group_bus.drain(limit=10)
        if not inputs:

            #   drain 空时检查累积汇报是否到期 (需求周期结束 → 合并为一条)。
            try:
                self._maybe_flush_summary()
            except Exception:
                pass
            return 0

        # ── abort 优先处理 (不管在队列什么位置, 一律排到首位) ──
        normal_inputs: list[StandardEvent] = []
        has_abort = False
        abort_ids: set[str] = set()
        sub_chat = False
        for evt in inputs:
            if evt.payload.get("_corrupt"):
                self._escalate_poison(evt)
                continue
            if evt.type.value == "system_event" and evt.payload.get("action") == "abort":
                self.preempt()
                has_abort = True
                abort_ids.add(evt.id)
            else:
                normal_inputs.append(evt)
                if evt.payload.get("sub_chat"):
                    sub_chat = True

        # abort 事件已处理完 → ack 掉, 不阻塞后续
        if has_abort:
            for eid in abort_ids:
                try:
                    self.group_bus.ack(eid)
                except Exception:
                    pass

        if not normal_inputs:
            if has_abort:
                self._clear_stop_signal()  # 处理完 abort → 复位, 下一轮绿灯
            return len(inputs)


        #   曾把攒下的一批任务输入 (多 human_request) 合成一次 API 调用 → 发 N 条只回
        #   1 条 (前端 pending-send 只缓解排队, 后端批量处理才根治 — 实测 3 条→1 回复)。
        #   多任务触发 → 保留第一个 + 非任务输入, 其余**不 ack** (bus 游标不推进,
        #   下轮重取) → 每条消息独立回复、不吞。
        def _is_task_input(e: StandardEvent) -> bool:
            t = getattr(e.type, "value", e.type) or ""
            return (t in ("human_request", "agent_delegate")
                    or (t == "system_event"
                        and (e.payload or {}).get("event_type")
                        in ("TASK_CREATED", "COLLAB_STARTED", "PLAN_READY", "WAKE")))
        _task_inputs = [e for e in normal_inputs if _is_task_input(e)]
        if len(_task_inputs) > 1:
            _first_id = _task_inputs[0].id
            normal_inputs = [e for e in normal_inputs
                             if e.id == _first_id or not _is_task_input(e)]

        #   WAKE) 或 **MEMORY_SUMMARY** (memory_manager 收条是设计行为) —
        #   纯内部感知事件 (TASK_PHASE_COMPLETE/AGENT_FAILED/TASK_ESCALATED/
        #   MEMORY_SUMMARY_ACK) 的处理结果**不回复用户** (静默进 Session, main
        #   下次任务能看到"worker/memory-manager 完成了") — 曾 main 对 memory 链路
        #   事件重复回复 (Axiom工作流实测: 每条 human_request 回 2 次)。
        has_task_trigger = bool(_task_inputs)
        has_memory_summary = any(
            (getattr(e.type, "value", e.type) == "MEMORY_SUMMARY")
            or ((e.payload or {}).get("event_type") == "MEMORY_SUMMARY")
            for e in normal_inputs)
        _reply_allowed = has_task_trigger or has_memory_summary

        # ②b (2026-08-15 用户原则「谁发的 memory 谁收完成信息」): MEMORY_SUMMARY_ACK
        #   定向送达 sender 后**静默收下** — 收条只是"已入库"确认, 无需 LLM 处理。
        #   曾过滤器不含该类型 → ACK 永久 pending (661 条堆积); 若直接喂 LLM →
        #   每条 ACK 一次 API 调用 (memory-manager 收条洪泛同款)。纯 ACK 输入 →
        #   ack 掉直接返回, 不构建上下文/不调 API; 与任务输入混批 → 照常随批处理。
        #   类型双表示兼容: 域类型列 (MEMORY_SUMMARY_ACK) 或 system_event+payload.event_type。
        def _is_ack(e: Any) -> bool:
            return ((getattr(e.type, "value", e.type) == "MEMORY_SUMMARY_ACK")
                    or ((e.payload or {}).get("event_type") == "MEMORY_SUMMARY_ACK"))
        _ack_only = all(_is_ack(e) for e in normal_inputs) if normal_inputs else False

        #   的 AgentLoop 对 MEMORY_SUMMARY 静默 ack — 写库 + MEMORY_SUMMARY_ACK 已由
        #   MemoryWritePipeline (consumer="memory_manager") 完成; 曾 AgentLoop 每收
        #   一条汇报调 LLM + report_result 发 TASK_PHASE_COMPLETE 给 main → 触发②。
        #   ② main 对 memory-manager 的收条类 TASK_PHASE_COMPLETE 静默 ack (不调
        #   LLM 不进 Session) — 曾 main 每轮处理收条调 LLM (Session 膨胀 604KB →
        #   DeepSeek 400) + LLM 基于删文件上下文反复 delegate → 无限循环烧 token
        #   (00:19-00:25 实测 ~120 条收条 + main 7351 delta)。worker 委派完成通知
        #   (source=coding 等) 不受影响 — 委派链感知照旧。
        _is_mm_receipt = (self._role == "memory_manager"
                          and all((getattr(e.type, "value", e.type) in ("MEMORY_SUMMARY", "MEMORY_SUMMARY_ACK")
                                   or (e.payload or {}).get("event_type") in ("MEMORY_SUMMARY", "MEMORY_SUMMARY_ACK"))
                                  for e in normal_inputs)) if normal_inputs else False
        _is_mm_tpc_receipt = (all(
            ((e.payload or {}).get("event_type") == "TASK_PHASE_COMPLETE"
             or getattr(e.type, "value", e.type) == "TASK_PHASE_COMPLETE")
            and str(getattr(e, "source", "") or "").startswith("memory-manager")
            for e in normal_inputs) if normal_inputs else False)
        if _ack_only:
            self.group_bus.ack_all(normal_inputs, failed=False)
            return len(inputs)
        if _is_mm_receipt:
            # memory_manager 对 MEMORY_SUMMARY 静默处理 — 写库+ACK 已由 pipeline
            # 完成; 曾每收一条汇报调 LLM + report_result 发收条给 main → 无限循环。

            # 仅防御 (配置错误时) — keep_pending 推进自己的游标, 不置 done
            # (汇报归 pipeline, 防竞态: AgentLoop 抢先置 done → pipeline 读不到)。
            try:
                for e in normal_inputs:
                    self.group_bus.ack(getattr(e, "id", ""), failed=False,
                                       keep_pending=True)
            except Exception:
                pass
            return len(inputs)
        if _is_mm_tpc_receipt:
            # main 对 memory-manager 收条: 不调 LLM (曾触发循环: LLM 基于删文件
            # 上下文反复 delegate), 但原文直写 Session (main 下次任务能看到
            # memory 已入库 — 与 test_internal_event_does_not_reply 语义一致)。
            try:
                for e in normal_inputs:
                    _src = str(getattr(e, "source", "") or "")
                    _sum = str((e.payload or {}).get("summary") or "")[:200]
                    self._session.append({"role": "user",
                                          "content": f"[系统] {_src} 记忆收条: {_sum}"})
                self._session.save()
            except Exception:
                pass
            self.group_bus.ack_all(normal_inputs, failed=False)
            return len(inputs)

        self._clear_stop_signal()  # 新一轮开始, 清上轮残余
        self._set_status_running()
        result: Any = None

        #   LLM error / Python 异常路径也把输入标成 done → 消息"从未回复却已消费",
        #   永不重投也不可重试。现按结果区分: 正常 → 成功 ack; interrupted/error/
        #   异常 → failed ack (永久跳过 + 留审计, 不重投 — 防 API 持续故障时无限重试)。
        ack_failed = False

        #   harness session history 模式): 每任务从持久 session 加载原样消息,
        #   任务内工具往返原样 append, 成功才保存 (原子快照); 中断/失败回滚
        #   (session 保持任务前状态, 输入下轮重投不重复)。
        self._session_pre_len = len(self._session.messages)
        try:
            messages = self._build_context(normal_inputs)

            #   与主请求相同的 tools (harness: 复用前缀, tools 不省略防尾部错位)
            tools = self._build_tools()

            #   V4 Pro 对 API 可见工具目录强条件化 (modeltest 实测 91→99 档) —
            #   首轮只暴露锚定集 (file_read+shell, 对齐 dsh 的 read+pwsh),
            #   InteractionLoop 在首个 tool 往返后自动恢复全量 (_round_tools)。
            #   compact 摘要调用仍用全量 tools (前缀复用优先)。
            bootstrap_tools = self._bootstrap_tools()

            if getattr(self.interaction_loop, "api_engine", None) is not None:
                engine = self.interaction_loop.api_engine
                if getattr(engine, "compression_due", False):
                    compacted = engine.compact_if_needed(
                        messages, agent_id=self._agent_id, tools=tools)
                    if compacted is not None:
                        messages = compacted

                        #   compact = 大任务边界 — 压缩前把已累积的汇报合并入队

                        try:
                            self._maybe_flush_summary(force=True)
                        except Exception:
                            pass

                        #   历史被压缩后注入 memory — Level 0 概览 + 相关 Level 1,
                        #   补回压缩丢的关键信息 (放 user message, D2 不碰 system prefix)
                        memory_ctx = self._build_memory_context(normal_inputs)
                        if memory_ctx:
                            messages.append(ModelMessage(role="user", content=memory_ctx))
            result = self.interaction_loop.run(
                messages, self.agent, tools=tools,
                bootstrap_tools=bootstrap_tools,
                on_delta=self._delta_cb,
                on_reasoning=self._reasoning_cb,
                on_tool=self._tool_cb,
                on_tool_result=self._tool_result_cb)
            if result.interrupted:
                # 高优先输入抢占 — 本轮低优先推理被打断, 结果作废 → failed ack 重投
                ack_failed = True
                self._session_rollback()

                #   前端显示"⛔ 已中断"卡 (source=agent)。不阻塞: 抢占/abort 都发布。
                self._publish_interrupted()
                return 0

            #   回 2 次 — 第一次回复后 memory-manager 发 TASK_PHASE_COMPLETE/MEMORY_SUMMARY_ACK
            #   给 main → main 当作新输入又跑一轮 → 基于 Session 上下文重复回复用户):
            #   **内部事件 (TASK_PHASE_COMPLETE/MEMORY_SUMMARY_ACK 等非任务触发) 的处理
            #   结果不回复用户** — 结果照常进 Session (main 下次任务能看到"memory-manager
            #   完成了"), 但静默不发布 assistant_text; 只有任务触发 (human_request/
            #   agent_delegate/WAKE 等) 才回复。
            self._handle_output(result, sub_chat=sub_chat, reply=_reply_allowed)
            # API 级错误 (引擎重试后仍失败) → failed ack, 不再伪装成功
            ack_failed = bool(getattr(result, "error", None))
        except Exception:
            # 异常路径: failed ack + 原样上抛 (run() 日志记录) — 消息不被吞
            ack_failed = True
            self._session_rollback()
            raise
        finally:

            if not ack_failed:
                self._session_commit(messages)
            self.group_bus.ack_all(normal_inputs, failed=ack_failed)
            self._save_checkpoint(result)
            self._set_status_ready()

            try:
                self._maybe_auto_summary(normal_inputs, result, sub_chat)
            except Exception:
                pass
        return len(inputs)


    def _escalate_poison(self, evt: Any) -> None:
        """P-1 (2026-08-06): 曾 `from src.events.bus import get_event_bus` 但该模块不存在
        (get_event_bus 实为 api_server.py 内部函数) → ImportError 被 except:pass 吞 → 上报永不发生。
        改用构造时注入的 self.system_bus (L3 System Bus, daemon 上下文正确)。"""
        if self.system_bus is None:
            return
        try:
            from src.interaction.protocol import EventType, StandardEvent
            se = StandardEvent(
                source=self.agent.id, target=self.agent.manager_id or "main",
                type=EventType.system_event, priority=5,
                payload={
                    "event_type": "POISON_EVENT_DETECTED",
                    "raw_event_id": evt.id,
                    "raw_type": evt.payload.get("_corrupt_protocol", "unknown"),
                    "error": f"Corrupt protocol type in event {evt.id}",
                    "from_agent": self.agent.id,
                })
            self.system_bus.publish_standard(se)
        except Exception:
            logger.warning("_escalate_poison 失败 (non-critical)", exc_info=True)

    def _clear_stop_signal(self) -> None:
        """N17: 复位 stop_signal — 新一轮开始前清上次中断标志。"""
        iloop = getattr(self, "interaction_loop", None)
        stop = getattr(iloop, "stop_signal", None)
        if stop is not None:
            stop.clear()

    def preempt(self) -> None:
        """N17 优先级抢占入口 — 线程池/外部调用: 中断当前推理, 让新高优先输入尽快处理。

        stop_signal 由 interaction_loop 逐 tool-call round 检查 (loop.py) →
        当前 round 中断 → 本轮 run 返回 interrupted → 下一轮 drain 高优先输入排最前。
        """
        iloop = getattr(self, "interaction_loop", None)
        stop = getattr(iloop, "stop_signal", None)
        if stop is not None:
            stop.set()
            logger.info("agent %s 收到高优先抢占信号", self._agent_id)



    def _build_context(self, inputs: list[StandardEvent]) -> list[ModelMessage]:
        """固定 system prompt + [模型] 稳定前缀; 目录/项目 = user 快照; session 原样展开。


        agent loop 谁家好就用谁的): 曾每任务重建上下文 + 事件库查询重组历史 (二手
        转述, LLM 不信任 → 重读文档; 工具结果风暴 → 真实干活命中率 62-79%)。
        现: **session 原样消息列表展开** (append-only, 字节级稳定 → 前缀缓存结构性
        命中 99%+; LLM 看到自己干过活的完整真实记录 → 不再重读)。
        P0-1/P0-2 保留: system 段只留静态 (角色+模型), 目录/项目是位置固定的
        user 快照 — 前缀缓存命中范围最大化。
        """
        messages: list[ModelMessage] = []
        sys_text = self._load_system_prompt()

        #   V4 对首轮 system prompt + 工具 schema 强条件化 (modeltest: 完整 25 工具
        #   + 长 prompt → 91-92; 首轮 RL 对齐 persona + 2 工具 → 98-99)。新会话
        #   (session 无工具往返) 首任务用**英文 RL 对齐短 persona** (角色+项目+铁律),
        #   首调后 (session 有工具历史) 恢复完整中文角色 prompt — 与 dsh 的
        #   "minimal persona 全程 + 首轮窄工具" 语义等价 (persona 任务级固定,
        #   工具轮级晋升, 缓存影响 = 每 agent 一次 bootstrap→完整 切换)。
        if self._should_bootstrap_persona():
            bp = self._load_bootstrap_prompt()
            if bp:
                sys_text = bp
        if sys_text:
            messages.append(ModelMessage(role="system", content=sys_text))
        if self._model:
            messages.append(ModelMessage(role="system",
                                         content=f"[模型] {self._model} (实例锁定)"))

        agent_dir = self._build_agent_directory()
        if agent_dir:
            messages.append(ModelMessage(role="user", content=agent_dir))

        input_text = self._format_inputs(inputs)
        if self._current_project:
            messages.append(ModelMessage(
                role="user",
                content=f"[项目] {self._current_project} (本项目专属实例, 只处理本项目事务)"))

        messages.extend(self._session.to_models())
        # 本轮输入 append 进 session (内存; 成功才保存, 中断/失败回滚)
        self._session.append({"role": "user", "content": input_text})
        messages.append(ModelMessage(role="user", content=input_text))
        return messages

    # ── 持久 Session 辅助 (54) ─────────────────────────────

    def _session_commit(self, messages: list[ModelMessage]) -> None:
        """任务成功 → 从 messages 提取 session 新内容 (去前缀标记) 并原子保存。

        提取规则: 跳过 system 消息 + [Agent 目录]/[项目] 前缀 user 快照 —
        其余 (历史 + 输入 + 工具往返 + compact 摘要) 全属会话。
        """
        try:
            from src.model_adapter.base import ModelMessage

            kept: list[dict] = []
            for m in messages:
                role = getattr(m, "role", "user")
                content = str(getattr(m, "content", "") or "")
                if role == "system":
                    continue
                if content.startswith("[Agent 目录]") or content.startswith("[项目]"):
                    continue
                kept.append({
                    "role": role,
                    "content": content,
                    "tool_call_id": getattr(m, "tool_call_id", None),
                    "tool_calls": getattr(m, "tool_calls", None),
                    "reasoning_content": getattr(m, "reasoning_content", None),
                })
            self._session.reset(kept)
            self._session.save()
        except Exception:
            logger.exception("session commit 失败 (agent %s)", self._agent_id)

    def _session_rollback(self) -> None:
        """中断/失败 → 回滚到任务前状态 (丢弃未保存的输入 append)。"""
        try:
            pre = getattr(self, "_session_pre_len", None)
            if pre is not None and len(self._session.messages) > pre:
                self._session.messages = self._session.messages[:pre]
        except Exception:
            pass


    def _build_agent_directory(self) -> str:
        """Agent 目录节 (39 d AD-1) — registry 快照: id/模板/状态/manager。


        换项目/换 model_hint 即改写字符串 → 该 agent (以及共享 registry 的
        所有 agent) 第 2 条 system 消息变化 → DeepSeek 前缀缓存全量 miss。
        现按**稳定事实键**缓存: 键 = (id, 模板, 项目, model_hint, 归属) 元组
        (不含 status — 文本本就只过滤 terminated 不含状态), 事实未变 → 复用
        上次文本; 事实变化 (spawn/terminate/换配置) → 重建 (LLM 需要看到新事实,
        此时 miss 不可避免且正确)。

        system 改 **user 尾部快照** (_build_context) — 目录变化不再改写 system
        前缀, 只影响 user 段命中范围; 本方法仍保证"事实未变 → 字节不变"。
        """
        try:
            agents = self.registry.list_agents()
        except Exception:
            return ""
        # 稳定键: 排序保证与文本顺序一致 (列表序变化不触发重建)

        #   "AgentStatus.TERMINATED", 恒不匹配 → terminated agent 从未被过滤。
        #   改用 .value 模式 (与 daemon.py 一致), 死亡残渣真正不占目录。
        alive = sorted(
            (a for a in agents
             if getattr(getattr(a, "status", None), "value", None) != "terminated"),
            key=lambda a: getattr(a, "id", ""))
        key = tuple(
            (a.id, a.template_id, getattr(a, "project", "") or "",
             getattr(a, "model_hint", ""), getattr(a, "manager_id", ""))
            for a in alive)
        if key == self._dir_cache_key:
            return self._dir_cache_text
        lines: list[str] = []
        for a in alive:
            tpl = getattr(a, "template_id", "?")
            mgr = getattr(a, "manager_id", "")
            proj = getattr(a, "project", "") or ""

            #   main 一眼知道谁有外部检索工具 — 论文/GitHub/网络任务直接委派, 不说"没工具"
            cap = _TEMPLATE_CAPS.get(tpl, "")
            cap_suffix = f" [{cap}]" if cap else ""
            if proj:
                lines.append(f"- {a.id} ({tpl}, {getattr(a, 'model_hint', '')}, 项目:{proj}, 归属:{mgr}){cap_suffix}")
            else:
                lines.append(f"- {a.id} ({tpl}, {getattr(a, 'model_hint', '')}, 归属:{mgr}){cap_suffix}")
        if not lines:
            self._dir_cache_key = key
            self._dir_cache_text = ""
            return ""
        # 顶部说明目录用途 + 强制实时查 (AD-2 prompt 路径强化)
        text = ("[Agent 目录] (39 d 存在性快照, 可能过时。"
                "要指挥/派发某 agent 前必须先 agent_tree 实时查最新 id 和状态):\n"
                + "\n".join(lines))
        self._dir_cache_key = key
        self._dir_cache_text = text
        return text

    def _load_system_prompt(self) -> str:
        """从 config/templates/<role>.md 读角色 prompt (40 子 Agent prompt)。"""
        from src.paths import PROJECT_ROOT
        path = PROJECT_ROOT / "config/templates" / f"{self._role}.md"
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    # ── 54 §B: persona 锚定 (dsh anchored-standard 移植, 2026-08-15) ──

    _BOOTSTRAP_ROLE_EN = {
        "main": "the main coordinating agent (orchestrates sub-agents, delegates large "
                "tasks, summarizes reports)",
        "planner": "the planning agent (breaks tasks into plans)",
        "memory_manager": "the memory management agent (summarizes and stores "
                          "project knowledge)",
        "coding": "the coding worker agent (implements and verifies code)",
        "research": "the research agent (searches papers and repositories)",
        "experiment": "the experiment agent (runs and monitors experiments)",
        "archiver": "the archiver agent",
        "reviewer": "the review agent",
        "sub_research": "the sub research agent",
    }

    def _should_bootstrap_persona(self) -> bool:
        """新会话 (session 无工具往返) 才用锚定 persona — 老会话保持完整 prompt
        (前缀缓存稳定 + 角色信息完整)。env AGENT_BOOTSTRAP_PROMPT=0 关闭 (A/B)。
        """
        import os
        if os.environ.get("AGENT_BOOTSTRAP_PROMPT", "1") == "0":
            return False
        try:
            return not any(
                str(m.get("role")) == "tool" for m in self._session.messages)
        except Exception:
            return False

    def _load_bootstrap_prompt(self) -> str:
        """RL 对齐短 persona (英文, 对齐 dsh minimal 'You are a helpful software
        engineer assistant.' 的分布): 角色一句话 + 项目 + 铁律。


        工具 schema 与完整 prompt 提供; 切换只发生一次 (bootstrap→完整), 之后
        前缀缓存稳定 (每 agent 仅一次 miss, 与 dsh 接受工具目录变化一致)。
        """
        try:
            role_desc = self._BOOTSTRAP_ROLE_EN.get(self._role, self._role)
            proj = self._current_project or "(project)"
            agent_id = self._agent_id or self._role
            return (
                "You are a helpful software engineer assistant. "
                f"You are {role_desc} for project {proj} (agent id {agent_id}). "
                "Turn the user's request into completed work: explore first, "
                "verify facts from files and knowledge before acting, and use "
                "your available tools. Do not guess — look it up. "
                "After your first tool call, the full tool catalog becomes "
                "available."
            )
        except Exception:
            return ""

    def _format_inputs(self, inputs: list[StandardEvent]) -> str:
        """输入流 → 文本 (按协议类型格式化, 给 LLM)。"""
        lines: list[str] = []
        for se in inputs:
            p = se.payload or {}
            content = str(p.get("content") or "")
            if se.type == EventType.human_request:

                self._current_project = getattr(se, "project", "") or (p.get("project") or "")

                #   曾 files 不进 LLM 输入 → agent 完全无感知。现在列出附件
                #   (文件名+路径), LLM 可主动调 visual_analyze 工具看图。
                parts = [f"[用户消息] {content}"] if content else ["[用户消息] (仅附件)"]
                files = p.get("files") or []
                if files:
                    fdesc = []
                    for f in files:
                        fname = f.get("filename", "?") if isinstance(f, dict) else "?"
                        fpath = f.get("path", "") if isinstance(f, dict) else ""
                        fdesc.append(f"{fname}({fpath})")
                    parts.append(f"[附件] {'; '.join(fdesc)}")
                lines.append(" ".join(parts))
            elif se.type == EventType.agent_delegate:

                #   main 委派 coding:g 干活, coding 对话区看不到 — 曾此分支**不继承
                #   project** → worker 干活时 _current_project 空 → 回复/工具事件
                #   proj='' → 前端按项目过滤 → 对话区空白)。与系统事件分支对齐:
                #   委派也继承项目 (只补首次非空, 防 worker 全局事件覆盖)。
                if not self._current_project:
                    self._current_project = (getattr(se, "project", "")
                                             or (p.get("project") or ""))
                lines.append(f"[任务派发 from {se.source}] {p.get('event_type', '')} {content or p}")
            elif se.type == EventType.agent_report:
                lines.append(f"[汇报 from {se.source}] {p.get('event_type', '')} {content or p}")
            elif se.type == EventType.approval:
                lines.append(f"[人确认] {p.get('event_type', '')} {content or p}")
            else:

                #   收条写"收到 main_4 汇报"实为 main_7): 系统事件 (MEMORY_SUMMARY /
                #   TASK_PHASE_COMPLETE / AGENT_FAILED 等域类型) 曾**无来源标注**
                #   ([系统事件] MEMORY_SUMMARY {...}) → LLM 看不到来源, 只能从
                #   Agent 目录猜 → 幻觉引用错误 agent (目录含全部项目 agent)。
                #   现在统一带 `from {se.source}` (与汇报分支对齐)。

                #   _current_project → 收条回复 proj='' → 项目视图过滤后不可见)。
                if not self._current_project:
                    self._current_project = (getattr(se, "project", "")
                                             or (p.get("project") or ""))
                lines.append(f"[系统事件 from {se.source}] {p.get('event_type', '')} {content or p}")
        return "\n".join(lines) or "(无输入)"



    def _build_tools(self) -> list[dict]:
        """agent 可见工具 = direct_use 白名单本地工具 + 协作工具 (按角色矩阵)。


        tools 全部缓存未命中 (实测每次 ~2K token 白烧)。description 截断压缩 schema,
        省 token 且 LLM 更聚焦 (工具名 + 短描述足够)。集中改这里, 不碰工具定义。
        """
        from src.tools.base import ToolRegistry

        schemas: list[dict] = []
        for s in ToolRegistry.get_schemas_sorted():
            if self.permissions.can_direct_use(self._role, s["name"]):
                schemas.append(s)
        for name in COLLAB_TOOL_ROLES:
            if self._role in COLLAB_TOOL_ROLES[name]:
                schemas.append(COLLAB_TOOL_SCHEMAS[name])
        schemas.sort(key=lambda s: s["name"])
        for s in schemas:
            self._compact_schema(s)
        return schemas

    def _bootstrap_tools(self) -> list[str] | None:
        """首轮工具锚定集 (2026-08-14, dsh anchored-standard 移植, 54 §B)。

        V4 Pro 对 API 可见工具目录强条件化 (modeltest 实测: 全量 25 工具 → 91-92,
        首轮 2 工具 → 98-99)。首轮只暴露「读 + 执行」两个最基础工具 (对齐 dsh 的
        read+pwsh), InteractionLoop 在首个 tool 往返后自动恢复全量。

        返回: 锚定工具名列表; None = 不锚定 (env AGENT_BOOTSTRAP_TOOLS=0 关闭,
        A/B 对比用)。协作工具 (delegate_task 等) 首轮也隐藏 — dsh 首轮同样
        没有 subagent/协作工具, 模型先探索再协作。
        """
        import os
        if os.environ.get("AGENT_BOOTSTRAP_TOOLS", "1") == "0":
            return None
        try:
            from src.tools.base import ToolRegistry
            available = {s["name"] for s in ToolRegistry.get_schemas_sorted()}
            # 读 + 执行 (dsh anchored-standard: pwsh/read; Linux: bash/read)
            base = ["file_read", "shell"]
            # 平台差异: Windows 无 bash 语义但 shell 工具都在; 保持通用集
            return [n for n in base if n in available] or None
        except Exception:
            return None

    @staticmethod
    def _compact_schema(s: dict, max_desc: int = 60, max_param_desc: int = 40) -> None:
        """原地压缩工具 schema — 顶层 description ≤60 字符, 参数 description ≤40 字符。"""
        desc = s.get("description") or ""
        if len(desc) > max_desc:
            s["description"] = desc[:max_desc - 3] + "..."
        params = s.get("parameters")
        if isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict):
                for pspec in props.values():
                    if isinstance(pspec, dict):
                        pd = pspec.get("description") or ""
                        if len(pd) > max_param_desc:
                            pspec["description"] = pd[:max_param_desc - 3] + "..."

    # ── D7 流式回调 (方案 Z: 引擎不推事件, 前端事件 AgentLoop 单点推送) ──

    def _delta_cb(self, text: str) -> None:
        """API 流式 delta → frontend 推送 agent_delta。"""
        try:
            se = StandardEvent(
                source=self._agent_id, target=None,
                type=EventType.agent_delta, priority=1,
                payload={"event_type": "assistant_delta", "content": text},
                project=self._current_project)
            if self.frontend is not None:
                self.frontend.push(se)
            elif self.system_bus is not None:
                evt = self.system_bus.publish_standard(se)
                self._track_seq(evt)
        except Exception:
            pass

    def _reasoning_cb(self, text: str) -> None:
        """ 2026-08-16 (用户拍板参照 DSH 修工作区思维链打字机): reasoning
        delta 实时推送 — 曾只有 agent_report 的最终完整 reasoning_content, 前端
        拿到完整文本后 setInterval 模拟打字 (假节奏/打完才显示/展开才打)。
        现逐 delta 推 agent_delta (payload.event_type=assistant_reasoning), 前端
        按到达节奏累积渲染 (DSH reasoning-delta 语义)。"""
        try:
            se = StandardEvent(
                source=self._agent_id, target=None,
                type=EventType.agent_delta, priority=1,
                payload={"event_type": "assistant_reasoning", "content": text},
                project=self._current_project)
            if self.frontend is not None:
                self.frontend.push(se)
            elif self.system_bus is not None:
                evt = self.system_bus.publish_standard(se)
                self._track_seq(evt)
        except Exception:
            pass

    def _tool_cb(self, tc: dict) -> None:
        """tool_call 执行前 → 推 tool_start (前端工具进度卡, 46 )。
        N5 D3 (2026-08-06 第三次核查): 曾 gate frontend → 生产 daemon 工具卡永不死数据。
        修复: 双通道 — frontend 存在推 frontend, 否则落 System Bus (SSE 可拾取)。"""
        try:
            se = StandardEvent(
                source=self._agent_id, target=None,
                type=EventType.system_event, priority=2,
                payload={"event_type": "tool_start",
                         "tool": tc.get("name", "unknown"),
                         "tool_call_id": tc.get("id", ""),
                         "input": tc.get("arguments", {})},
                project=self._current_project)
            if self.frontend is not None:
                self.frontend.push(se)
            elif self.system_bus is not None:
                evt = self.system_bus.publish_standard(se)
                self._track_seq(evt)
        except Exception:
            pass

    def _tool_result_cb(self, tc: dict, tool_result: Any) -> None:
        """tool_call 执行后 → 推 tool_result (前端工具完成卡,   修复 2026-08-08)。

        曾 (interaction/loop.py) 工具执行结果只 append 到内部 tool_results,
        从不发事件 → 前端只有 tool_start 执行中卡, 永远无完成/失败卡。
        现: 双通道 — frontend 存在推 frontend, 否则落 System Bus (SSE 可拾取)。
        payload 对齐前端 EventCard `tool_result` 分支期望字段。
        """
        try:
            success = bool(getattr(tool_result, "success", False))
            output = getattr(tool_result, "output", None)
            error = getattr(tool_result, "error", "") or ""
            meta = getattr(tool_result, "metadata", None) or {}
            se = StandardEvent(
                source=self._agent_id, target=None,
                type=EventType.system_event, priority=2,
                payload={"event_type": "tool_result",
                         "tool": tc.get("name", "unknown"),
                         "tool_call_id": tc.get("id", ""),
                         "success": success,
                         "output": output if output is not None else (error or "(无输出)"),
                         "input": tc.get("arguments", {}),
                         "elapsed_ms": meta.get("latency_ms", 0) if isinstance(meta, dict) else 0},
                project=self._current_project)
            if self.frontend is not None:
                self.frontend.push(se)
            elif self.system_bus is not None:
                self.system_bus.publish_standard(se)
        except Exception:
            pass

    def _publish_interrupted(self) -> None:
        """ 2026-08-08 (用户要求): 发布中断确认事件 — 前端显示"⛔ 已中断"卡。

        agent 被 preempt/abort 中断后发布 (source=agent)。双通道同 _tool_cb。
        """
        try:
            se = StandardEvent(
                source=self._agent_id, target="human",
                type=EventType.system_event, priority=2,
                payload={"event_type": "agent_interrupted",
                         "content": "已中断"},
                project=self._current_project)
            if self.frontend is not None:
                self.frontend.push(se)
            elif self.system_bus is not None:
                evt = self.system_bus.publish_standard(se)
                self._track_seq(evt)
        except Exception:
            pass

    # ── 输出处理 ──────────────────────────────────────────

    def _handle_output(self, result: Any, sub_chat: bool = False,
                       reply: bool = True) -> None:
        if result.interrupted:
            return  # 高优先级抢占 → 下轮处理新输入
        if result.error:
            logger.warning("agent %s API loop 错误: %s (留 repair_pipeline 处理)",
                           self._agent_id, result.error)
            return
        if result.final_text and reply:

            #   → 结果已进 Session (commit), 但不发布 assistant_text — 防 main
            #   对 memory 链路事件 (TASK_PHASE_COMPLETE 等) 重复回复用户
            self._reply_to_human(result.final_text, sub_chat=sub_chat,
                                 reasoning_content=getattr(result, "reasoning_content", None),
                                 reasoning_time_ms=getattr(result, "reasoning_time_ms", 0))



    def _maybe_auto_summary(self, normal_inputs: list, result: Any,
                            sub_chat: bool = False) -> None:
        """任务结束自动汇报 — 只对"任务发起"输入 (human_request/委派/唤醒) 汇报,
        中间工具轮不报。summary 由模型一句话生成, 失败静默跳过。

        to_seq = 本任务最后发布的事件 seq (Manager 水位从上次汇报续 →
        防重复汇报 + 增量窗口: 只输入距离上次汇报到现在的工作流, 用户拍板)。
        """
        if sub_chat:
            return  # 子对话非任务, 不自动汇报
        task_trigger = False
        for i in normal_inputs:
            t = getattr(i, "type", None)
            tv = t.value if t is not None else ""
            if tv in ("human_request", "agent_delegate"):
                task_trigger = True
                break
            if tv == "system_event" and (i.payload or {}).get("event_type") in (
                    "TASK_CREATED", "COLLAB_STARTED", "PLAN_READY", "WAKE"):
                task_trigger = True
                break
        if not task_trigger:
            return

        text = str(getattr(result, "final_text", "") or getattr(result, "content", "") or "").strip()
        if not text:
            return

        #   run_once → 总结 LLM 调用慢 (限流/模型思考) 时 agent 卡住, 新消息堆积延迟。
        #   现在主循环立即继续下一条; 总结线程独立调引擎 + 落 bus (失败静默)。
        #   🔒 线程安全: apply_repair 全静态无状态 / adapter config 不可变 / HTTP 独立。

        #   乱序会被 memory 水位 (from=水位+1) 当重复跳过 → 丢记忆。

        #   累积到 pending, 空闲/超限/compact 时合并为一条 (需求周期 = 大任务)。
        try:
            pending = self._summary_pending.setdefault(self._current_project, [])
            pending.append((text, self._last_seq))
            self._last_task_ts = time.time()
        except Exception:
            pass  # 累积异常 → 静默跳过 (汇报非关键, 不阻塞主流程)

    def _maybe_flush_summary(self, force: bool = False) -> None:
        """大任务边界 flush: 累积汇报合并为一条 MEMORY_SUMMARY (异步 LLM 总结)。

        触发边界 (用户拍板「完成一个大任务再汇报」):
          - 空闲: 距最后任务输入 ≥ SUMMARY_FLUSH_IDLE_S → 需求周期结束, 合并
          - 超限: 累积 ≥ SUMMARY_FLUSH_MAX 条 → 强制 flush (防持续活跃永不汇报)
          - compact: force=True → 上下文压缩前立即合并 (压缩边界防丢经验)

        每项目独立合并 (agent 可能服务多项目); workflow_to_seq 取窗口内最大
        (memory Manager 水位从上次汇报续, 增量窗口不重不漏)。失败静默。
        """
        if not self._summary_pending:
            return
        if not force:
            total = sum(len(v) for v in self._summary_pending.values())
            if (time.time() - self._last_task_ts) < self.SUMMARY_FLUSH_IDLE_S \
                    and total < self.SUMMARY_FLUSH_MAX:
                return  # 大任务未结束 (仍在活跃期) → 继续累积
        pending, self._summary_pending = self._summary_pending, {}
        self._last_task_ts = 0.0
        for project, items in pending.items():
            texts = [t for t, _ in items]
            last_seq = max((s for _, s in items), default=0)
            # 合并多段文本: 每段截断 + 总量上限 (总结 prompt 只取要点)
            merged = "\n\n".join(t[:800] for t in texts)[:4000]
            try:
                self._summary_queue.put((merged, project, last_seq))
            except Exception:
                pass

    def _summary_loop(self) -> None:
        """后台线程 (每 agent 一个, __init__ 启动): FIFO 处理自动汇报总结。

        不阻塞 agent loop; 保 workflow_to_seq 水位顺序 (乱序会被 memory 当重复跳过)。
        stop_event 置位即退出 (daemon=True, agent 终止丢弃剩余汇报)。
        """
        while not self.stop_event.is_set():
            try:
                text, project, last_seq = self._summary_queue.get(timeout=1.0)
            except Exception:
                continue  # 空队列超时 → 再查 stop
            try:
                self._summarize_and_publish(text, project, last_seq)
            except Exception:
                logger.exception("agent %s 自动汇报失败 (non-critical)", self._agent_id)

    def _summarize_and_publish(self, text: str, project: str, last_seq: int) -> None:
        """总结 + 发 MEMORY_SUMMARY (失败静默, 汇报非关键)。


        合并输出 (大任务窗口), 提示词提示模型概括要点即可。
        """
        engine = getattr(self.interaction_loop, "api_engine", None)
        if engine is None or not hasattr(engine, "complete"):
            return
        prompt = ("用一两句话总结你刚完成的工作（可能包含多个小任务），"
                  "提炼关键结论、踩坑或经验，不超过80字，不要客套。\n\n"
                  "你刚才的输出：\n"
                  f"{text[:2000]}")
        resp = engine.complete([ModelMessage(role="user", content=prompt)])
        summary = str(getattr(resp, "content", "") or "").strip()
        if not summary:
            return
        payload: dict[str, Any] = {
            "event_type": "MEMORY_SUMMARY",
            "summary": summary,
            "trigger": "auto",
        }
        if last_seq > 0:
            payload["workflow_to_seq"] = last_seq
        se = StandardEvent(
            source=self._agent_id, target=None,
            type=EventType.system_event, priority=3,
            payload=payload,
            project=project)  # 项目隔离: 汇报归当前任务项目
        if self.system_bus is not None:
            self.system_bus.publish_standard(se)

    def _build_memory_context(self, inputs: list) -> str:
        """🔒 : compact 后注入 memory — Level 0 概览 + 相关 Level 1。

        用户拍板"compact 完全后注入": 历史被压缩掉后, 用 memory 补回关键信息。
        - 读**当前项目**的 memory 目录 (Path(project)/"memory"; 无项目 → 框架根 memory)
        - Level 0 (OVERVIEW) 概览条目全给; Level 1 (CORE) 按输入关键词检索相关 top 3
        - 注入为 user message 内部 (D2: 不碰 system prefix 保 prefix cache)
        - 失败静默返回 "" (注入不阻塞主流程)
        """
        try:
            base = self._memory_base_path()
            if not base or not base.exists():
                return ""
            from src.memory.memory_manager import MemoryLevel, MemoryManager

            mgr = MemoryManager(base_path=str(base))
            # Level 0 概览: 无条件注入 (不依赖关键词命中 — compact 后必给项目概览)
            all_entries = mgr.query(keywords=None, limit=20).entries
            l0 = [e for e in all_entries if e.level == MemoryLevel.OVERVIEW][:3]
            # Level 1 相关: 按输入关键词检索 (关键词为空 → 用全量里 CORE 高权重)
            keywords = self._extract_memory_keywords(inputs)
            res = mgr.query(keywords=keywords, limit=10)
            l1 = [e for e in res.entries if e.level == MemoryLevel.CORE][:3]
            if not l1 and keywords:
                l1 = [e for e in all_entries if e.level == MemoryLevel.CORE][:3]
            if not l0 and not l1:
                return ""
            parts = ["<memory-context>（历史已压缩，以下为项目记忆，按需取用）"]
            for e in l0 + l1:
                body = str(e.content or "")[:200].replace("\n", " ")
                parts.append(f"[M-{e.level.value}] {e.title}: {body}")
            parts.append("</memory-context>")
            return "\n".join(parts)
        except Exception:
            return ""  # memory 注入失败不阻塞主流程

    def _memory_base_path(self) -> Path | None:
        """🔒 : 当前项目的 memory 目录 (项目隔离 — 每个项目自己的记忆)。"""
        proj = self._current_project or ""
        if proj:
            return Path(proj) / "memory"
        from src.paths import PROJECT_ROOT
        return PROJECT_ROOT / "memory"

    @staticmethod
    def _extract_memory_keywords(inputs: list) -> list[str]:
        """从输入文本提取检索关键词 (英文词 + 中文双字组, 复用 pipeline 提取逻辑)。"""
        text = ""
        for se in inputs:
            p = se.payload or {}
            text += " " + str(p.get("content") or "")
        from src.events.memory_write_lock import MemoryWritePipeline
        return MemoryWritePipeline._candidate_tags(text)[:8]

    def _reply_to_human(self, text: str, sub_chat: bool = False,
                        reasoning_content: str | None = None,
                        reasoning_time_ms: int = 0) -> None:
        """回复人 — Interaction Layer → 前端 Event Stream (01 )。

        双通道 (v2.0 生产接线补全):
          - frontend 存在 → 推 EventStreamHub (测试/独立使用)
          - 无 frontend (生产 daemon) → 写 System Bus (agent_report → /api/v2/events 可见)
        生产 daemon 的 AgentLoop 无 frontend 实例 → 回复落 bus, api_server 可查。



        """
        payload: dict[str, Any] = {"event_type": "assistant_text", "content": text}
        if sub_chat:
            payload["sub_chat"] = True

        if reasoning_content:
            payload["reasoning_content"] = reasoning_content
        if reasoning_time_ms > 0:
            payload["reasoning_time_ms"] = reasoning_time_ms
        se = StandardEvent(
            source=self._agent_id, target="human",
            type=EventType.agent_report, priority=1,
            payload=payload,
            project=self._current_project)
        if self.frontend is not None:
            try:
                self.frontend.push(se)
                return
            except Exception:
                logger.exception("回复人 frontend 推送失败, 落 bus 兜底")
        # 生产: 写 System Bus (target=human → /api/v2/events 可见)
        if self.system_bus is not None:
            try:
                evt = self.system_bus.publish_standard(se)
                self._track_seq(evt)
            except Exception:
                logger.exception("回复落 bus 失败")

    def _track_seq(self, evt: Any) -> None:
        """: 记录本任务最后发布的事件 seq (自动汇报的 workflow_to_seq)。"""
        if evt is not None and getattr(evt, "seq", 0) and evt.seq > self._last_seq:
            self._last_seq = evt.seq

    # ── 生命周期辅助 ──────────────────────────────────────

    def _set_status_running(self) -> None:

        #   枚举 → _in_transitions 恒 False → ValueError → except:pass 吞 → 所有 agent
        #   永远停在 READY, 前端状态树从不显示 RUNNING (B2 的一部分)。必须传枚举。
        try:
            from src.agent.models import AgentStatus
            self.registry.transition(self._agent_id, AgentStatus.RUNNING)
        except Exception:
            pass

    def _set_status_ready(self) -> None:
        # N4 (2026-08-06 第三次核查): 曾直接 transition(READY) 无 TERMINATED 检查 →
        #   api_server 设 TERMINATED 后下一轮 run_once → _set_status_ready 覆盖回 READY
        #   → _reap_terminated 永不可见 → agent 永久存活。
        try:
            from src.agent.models import AgentStatus
            cur = self.registry.get(self._agent_id)
            if cur is not None:
                st = getattr(cur, "status", None)
                stv = getattr(st, "value", st) if st is not None else None
                if stv == "terminated":
                    return  # 已被 api_server 终止 — 不复活
            self.registry.transition(self._agent_id, AgentStatus.READY)
        except Exception:
            pass

    def _save_checkpoint(self, result: Any = None) -> None:
        """checkpoint 落盘 (21  Q1: task_state/todo/key_conclusions/memory_retrieval_keys)。

        R11 (2026-08-06): 曾永远写空桩 (task_state={}/todo=[]/key_conclusions=[]/status="ready")
        → 恢复协议读到的是空状态, running→paused 再恢复 = 失忆。现在从 interaction_loop
        结果提取真实状态: 最终文本/错误/轮数/工具数 + 从文本抽结论行。
        """
        try:
            status = "running" if (result is None or not result.final_text) else "ready"
            task_state: dict[str, Any] = {}
            key_conclusions: list[str] = []
            if result is not None:
                task_state = {
                    "last_final_text": (result.final_text or "")[:2000],
                    "last_error": result.error,
                    "rounds": getattr(result, "rounds", 0),
                    "tool_calls": len(getattr(result, "tool_calls", []) or []),
                }
                for line in (result.final_text or "").splitlines():
                    s = line.strip()
                    if s and (s.startswith(("- ", "• ", "结论", "发现", "结论:"))):
                        key_conclusions.append(s[:200])
                key_conclusions = key_conclusions[:20]
            self.registry.save_checkpoint(self._agent_id, {
                "agent_id": self._agent_id,
                "ts": datetime.now().isoformat(timespec="seconds"),
                "status": status,
                "task_state": task_state,
                "todo": [],
                "key_conclusions": key_conclusions,
                "memory_retrieval_keys": [],
            })
        except Exception:
            pass
