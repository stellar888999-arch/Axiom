"""



  daemon 线程反复调用 step() + 各写锁 pipeline 的 drain()，
  让 21/22/28/29 的全部事件链路在无人介入时持续运转。

循环组成（每一步都各自 ack 推进游标，at-least-once）:
  - AgentRuntime.step()      → REVIEW_REQUEST→评审 / AGENT_SLEEP→WAKE / TASK_CREATED→spawn
  - MemoryWritePipeline.drain() → MEMORY_SUMMARY→七步流水线 / REVIEW_RESULT→评审落库



  - AgentThreadPool — ThreadPoolExecutor 驱动每 Agent 主循环 (AgentLoop, N4) 独立线程。
    daemon 主循环管 System Bus (路由/调度/写锁), 线程池管 Agent 推理 (drain Group Bus → API loop)。
  - 监控: 每 tick 检查 future 异常退出 → 崩溃重启 (stop_event 未置位时)。
  - 周期维护 (TM-1): cleanup / purge / sweep 不变。


  不是 subprocess，不阻塞任何 agent）。空闲时轮询，有活时连轴转（不 sleep）快速排空。
"""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .agent.runtime import AgentRuntime
from .events.interface import IEventBus
from .events.memory_write_lock import MemoryWritePipeline
from .paths import PROJECT_ROOT


class AgentThreadPool:
    """daemon 线程池 (N6) — ThreadPoolExecutor 驱动每 Agent 主循环 (01  L1 + 决策18)。

    每 Agent = 池中一条独立线程 (大部分时间等 API I/O, GIL 影响忽略不计, 决策18)。
    N17 (P3 调度优化): 优先级排队 + 负载均衡 —
      - submit(loop, priority): 高优先 agent 插队优先 (priority 降序)
      - 配额: 活跃 loop 数 < max_workers 才直接提交; 超限排队 (等待队列按 priority 重排)
      - monitor(): 崩溃重启 + 从等待队列补位 (负载均衡)

    职责:
      - submit(loop, priority): 提交 AgentLoop.run (每 Agent 独立线程, 幂等)
      - monitor(): 崩溃重启 + 补位等待队列; future 异常退出且 stop_event 未置位 → 重提交
      - stop_all(): set 所有 loop 的 stop_event (daemon 停止时优雅退出)
      - preempt(agent_id): 高优先抢占 — 中断该 agent 当前推理 (N17, 转发 AgentLoop.preempt)
    """

    def __init__(self, max_workers: int = 32):
        self.executor = ThreadPoolExecutor(max_workers=max_workers,
                                           thread_name_prefix="agent")
        self.loops: dict[str, tuple[Any, Any]] = {}  # agent_id → (loop, future)
        self._waiting: dict[str, tuple[Any, int]] = {}  # agent_id → (loop, priority) 超限排队
        self._lock = threading.Lock()
        # H2: 崩溃退避 — 连续崩溃指数退避 (1/4/16/64s 封顶), 10 次连续崩溃 → 移出活跃集
        self._crash_count: dict[str, int] = {}
        self._crash_last: dict[str, float] = {}
        self._crash_backoff_max = 64.0
        self._crash_n_max = 10

    def ensure_capacity(self, n: int) -> None:
        """🔒  根治 (2026-08-10, 用户反馈"创建第3个项目main不反应"): 动态扩容。

        每个 agent 一条**常驻线程** (AgentLoop.run 无限循环, 永不退出) → 固定 max_workers
        是治标不治本: READY agent 数超限 → 进 waiting 队列 → 常驻 loop 永不退出 →
        waiting 永无空位 → 新项目 main 消息无人处理 (12→32 只是抬高门槛)。

        根治: 池容量**动态跟随 READY agent 数**。ThreadPoolExecutor 线程数固定, 但
        _max_workers 可改 (Python 3.12 _adjust_thread_count 读它) → 扩容后为等待任务
        启动新 worker。改完主动补位 waiting (等待队列里的 loop 现在容量够了)。
        """
        if n <= self.executor._max_workers:
            return
        self.executor._max_workers = n
        self._fill_from_waiting()  # 等待队列里的 loop 容量够了 → 提交执行

    def submit(self, loop: Any, priority: int = 0) -> None:
        """提交一个 AgentLoop 到线程池 (幂等 + 优先级排队, N17)。

        priority: 0=默认, 越高越优先。活跃 loop 数已达 max_workers 时入等待队列，
        空闲后 monitor() 按 priority 降序补位。
        """
        agent_id = getattr(loop, "_agent_id", None) or "agent"
        with self._lock:
            if agent_id in self.loops:
                _, fut = self.loops[agent_id]
                if not fut.done():
                    return  # 已在跑 (幂等)
            if len(self.loops) >= self.executor._max_workers:
                self._waiting[agent_id] = (loop, priority)
                return  # 超限 → 排队 (monitor 补位)
            self._start(loop, agent_id)

    def _start(self, loop: Any, agent_id: str) -> None:
        """启动一个 loop 线程 (假定已持锁)。"""
        future = self.executor.submit(loop.run)
        self.loops[agent_id] = (loop, future)
        self._waiting.pop(agent_id, None)

    def _fill_from_waiting(self) -> None:
        """负载均衡 (N17): 有等待队列且池有余量 → 按 priority 降序补位。

        自持锁 (monitor 锁外调用) — _start 假定持锁。
        """
        while True:
            with self._lock:
                if not self._waiting or len(self.loops) >= self.executor._max_workers:
                    break
                # 从等待队列取最高优先
                best_id = max(self._waiting, key=lambda k: self._waiting[k][1])
                loop, _ = self._waiting[best_id]
                self._start(loop, best_id)

    def preempt(self, agent_id: str) -> None:
        """N17 高优先抢占 — 中断指定 agent 当前推理 (转发 AgentLoop.preempt)。"""
        with self._lock:
            entry = self.loops.get(agent_id)
        if entry is None:
            return
        loop, _ = entry
        preempt = getattr(loop, "preempt", None)
        if preempt is not None:
            try:
                preempt()
            except Exception:
                pass

    def stop_agent(self, agent_id: str) -> bool:
        """P2 (2026-08-06): 永久停止指定 agent loop — set stop_event 使其退出主循环。
        _reap_terminated 曾只调 preempt (设 stop_signal, 被 _clear 清掉 → 僵尸线程)。
        返回是否找到并停止了目标 loop。"""
        with self._lock:
            entry = self.loops.get(agent_id)
        if entry is None:
            return False
        loop, _ = entry
        stop = getattr(loop, "stop_event", None)
        if stop is not None:
            stop.set()
            return True
        return False

    def monitor(self) -> int:
        """崩溃重启 + 补位 — 每 tick 调用。返回重启数。

        未来异常退出 (agent 主循环崩溃) 且 stop_event 未置位 → 重新提交 (崩溃恢复)。
        AgentLoop.run 内部已逐轮 try/except, 本方法是对未捕获异常的兜底。
        正常停止的 loop (stop_event 已 set) → 从活跃集移除 (释放池配额, N17 负载均衡)。
        顺带从等待队列补位 (负载均衡, N17)。


        每秒一次刷屏日志。现在: 连续崩溃指数退避 (1s→4s→16s→64s 封顶), N 次后移出活跃集。


        """
        import time as _time
        restarted = 0
        with self._lock:
            items = list(self.loops.items())
        # 第一遍: 锁外判断各 loop 状态, 决定重启/移除
        restart_queue: list[Any] = []
        for agent_id, (loop, future) in items:
            if not future.done():
                continue
            stop = getattr(loop, "stop_event", None)
            if stop is not None and stop.is_set():
                # 正常停止 (daemon 关闭/agent 终止) → 移除活跃集, 释放配额
                with self._lock:
                    self.loops.pop(agent_id, None)
                    self._crash_count.pop(agent_id, None)  # H2: 清理退避计数
                    self._crash_last.pop(agent_id, None)
                continue
            crashed = False
            try:
                future.result()  # 若抛异常 → 崩溃
            except Exception:
                crashed = True
            if crashed:
                n = self._crash_count.get(agent_id, 0) + 1
                self._crash_count[agent_id] = n
                self._crash_last[agent_id] = _time.monotonic()
                if n >= self._crash_n_max:
                    # 连续崩溃超上限 → 移除活跃集 (不再重试)
                    import logging
                    logging.getLogger("daemon").error(
                        "agent %s 连续崩溃 %d 次 → 移出活跃集 (H2)", agent_id, n)
                    with self._lock:
                        self.loops.pop(agent_id, None)
                    continue
                backoff = min(self._crash_backoff_max, 4 ** (n - 1))
                import logging
                logging.getLogger("daemon").warning(
                    "agent %s 主循环崩溃 (%d/%d) → 退避 %.0fs 后重启 (H2)",
                    agent_id, n, self._crash_n_max, backoff)
                # 在线程里 sleep 后重启 (不阻塞 monitor)
                self.executor.submit(lambda l=loop, aid=agent_id, s=backoff: (
                    _time.sleep(s), self.submit(l)))
                continue
            else:
                # 正常运行完毕 (无异常) → 重置退避计数
                self._crash_count.pop(agent_id, None)
                self._crash_last.pop(agent_id, None)
            restart_queue.append(loop)  # 重启 (异常或过早退出)
        # 第二遍: 锁外执行重启 + 补位 (避免死锁)
        for loop in restart_queue:
            self.submit(loop)
            restarted += 1
        self._fill_from_waiting()
        return restarted

    def stop_all(self) -> None:
        """set 所有 loop (含等待队列) 的 stop_event — 优雅停止各 Agent 主循环 (N17)。"""
        with self._lock:
            loops = [loop for loop, _ in self.loops.values()]
            loops += [loop for loop, _ in self._waiting.values()]
        for loop in loops:
            try:
                loop.stop_event.set()
            except Exception:
                pass

    def shutdown(self) -> None:
        self.stop_all()
        self.executor.shutdown(wait=False, cancel_futures=False)

    def wait_all(self, timeout: float = 10.0) -> None:
        """ 2026-08-13 审计 P1 (重启双跑窗口): 等待所有 loop future 结束 (带超时)。

        shutdown 后调用 — 旧 AgentLoop 线程可能阻塞在 DeepSeek API 调用中;
        不等待就释放 daemon.lock → 新 daemon 与未退出的旧线程同时 drain 同一
        group_bus / 写同一 state (双消费)。超时只告警不阻塞关闭。"""
        import concurrent.futures as _cf
        with self._lock:
            futures = [f for _, f in self.loops.values()]
            futures += [f for _, f in self._waiting.values()]
        if not futures:
            return
        done, _ = _cf.wait(futures, timeout=timeout)
        if len(done) < len(futures):
            import logging
            logging.getLogger("daemon").warning(
                "wait_all 超时: %d/%d loop 线程未退出 (可能阻塞在 API 调用中)",
                len(futures) - len(done), len(futures))


def build_agent_loop(agent: Any, bus: IEventBus, registry: Any,
                     frontend: Any | None = None,
                     *, manager_id: str | None = None,
                     full_bus: bool = False,
                     api_engine: Any | None = None,
                     permissions: Any | None = None,
                     cooldown: float = 1.0,
                     event_types: set[str] | None = None,
                     target_aliases: set[str] | None = None,
                     project: str | None = None) -> Any:
    """接线一个 Agent 的主循环 (N6): Group Bus + InteractionLoop + AgentLoop。

    agent: AgentIdentity — 需 template_id (决定 group/角色/tools/模型)。
    group_id = agent.template_id (main→Main Group FullBus, 其他→StandardBus)。
    api_engine: ApiLoopEngine (N5) 或 None → 默认 DeepSeek 引擎。
    event_types/target_aliases (B6): Group Bus 消费过滤 — main AgentLoop 只回
        human_request, 并用 target_aliases={"main"} 认 main 组目标 (见 build_agent_pool)。

        project 相等的事件。默认取 agent.project (隔离 agent 按项目分流)。
    """
    from .agent.api_loop import ApiLoopEngine, resolve_model
    from .agent.loop import AgentLoop
    from .events.group_bus import build_group_bus
    from .interaction.executor import InteractionExecutor
    from .interaction.loop import InteractionLoop

    group_id = getattr(agent, "template_id", None) or "main"

    #   曾依赖 build_group_bus 内部 _find_group_manager 找 manager, 多个同模板 worker
    #   时可能找到 terminated/别的 coding_N (如 coding_39) → 消息发 coding_1 无人消费。
    #   AgentLoop(agent=X) 必须配 group_bus(manager_id=X.id)。
    # B6 (2026-08-06): main 组也用 agent.id (main_1) 消费, 不再回退 "main" —
    #   "main" 消费身份归编排器 (协作事件), main AgentLoop 用 target_aliases={"main"}
    #   认组目标。两消费者各自游标, 不再共享 "main" 游标互相吞事件。
    if manager_id is None:
        manager_id = getattr(agent, "id", None) or ("main" if group_id == "main" else group_id)
    if project is None:
        project = getattr(agent, "project", "") or None  # 项目隔离 agent 带 project; 空 = 全局
    gb = build_group_bus(bus, registry, group_id,
                         full=(full_bus or group_id == "main"),
                         manager_id=manager_id,
                         event_types=event_types, target_aliases=target_aliases,
                         project=project)
    # R6 (2026-08-06): model_hint 接线 — 曾 ApiLoopEngine(model=None) → API 永远用
    #   service 默认 (flash), pro/reasoner agent 静默降级, 且 prompt 里 "[模型] pro"
    #   是骗 LLM 的。现在按 agent.model_hint 解析模型 id 传入引擎。

    #   就用覆盖的 (ProviderStore 提供 base_url/key); 无覆盖 → 默认档位 + 激活 provider。
    if api_engine is None:
        try:
            from src.server.agent_models import AgentModelStore
            rm = AgentModelStore().resolve_agent_model(
                getattr(agent, "id", ""), getattr(agent, "template_id", "main"))
            engine = ApiLoopEngine(model=rm["model_id"], provider_id=rm["provider_id"] or None)
        except Exception:
            engine = ApiLoopEngine(model=resolve_model(getattr(agent, "model_hint", None)))
    else:
        engine = api_engine
    ex = InteractionExecutor(bus=bus, registry=registry, permissions=permissions)
    # 方案 Z (2026-08-06): InteractionLoop 纯引擎 — 不持有 frontend、不推任何事件。
    #   delta/tool_start 经 run() 回调由 AgentLoop 推送, final 也由 AgentLoop._reply_to_human
    #   统一推送 → 前端事件单点出口, 根除曾"InteractionLoop+AgentLoop 双推 final" (N13)。
    iloop = InteractionLoop(executor=ex, api_engine=engine)
    return AgentLoop(agent=agent, group_bus=gb, interaction_loop=iloop,
                     registry=registry, system_bus=bus, frontend=frontend,
                     permissions=permissions, cooldown=cooldown)


def build_agent_pool(bus: IEventBus, registry: Any,
                     template_ids: list[str] | None = None,
                     frontend: Any | None = None,
                     max_workers: int = 32,
                     engine_factory: Any | None = None) -> AgentThreadPool:
    """v2.0 生产接线: 给每个 Group Manager 接 AgentLoop。

    每个 template (main/coding/research/...) 找一个 READY 的 agent 作为
    Group Manager → build_agent_loop → AgentThreadPool 驱动。人消息 → Group Bus →
    AgentLoop (真实 DeepSeek API) → 回复。

    template_ids: None → 全部 ready agent 自动获取 AgentLoop (spawn 的新 agent 也覆盖);
        传入列表 → 只接指定模板 (测试/选择性启用)。

    ⚠️ B6 (2026-08-06): main AgentLoop 消费身份 = 主协调实例 id (main_1),
        "main" 消费身份仍归编排器 (协作事件)。main AgentLoop 用
        event_types={"human_request"} 只回人消息 (不吃协作/系统广播),
        target_aliases={"main"} 认 main 组目标 (前端发 target="main")。

        隔离模板 (main/planner/memory_manager) 按 agent.project 严格过滤消费
        (全局实例 project='' 只收框架级事件, 项目实例只收自己项目 — 互不抢消息);
        worker (coding/research/experiment/reviewer/archiver) 全局复用 project=None
        (消费所有项目事件 — 委派链跨项目可达)。
    TaskExecutor 保留服务 TASK_CREATED 协作链 — 两条链并存, 互不冲突。
    """



    #   全局 6 + 项目×3 > 12 → 后接管的项目 agent 进等待队列永不补位 (loop 不退出)
    #   → 项目 main 永不跑 → 消息永久 pending。32 = 全局 6 + ~8 个项目 ×3。
    pool = AgentThreadPool(max_workers=max_workers)
    seen: set[tuple[str, str]] = set()
    # P0 (2026-08-07): template_ids=None → 自动覆盖全部 ready agent,
    #   不再硬编码导致 planner/memory_manager 无 AgentLoop → 消息永久 pending。
    allowed = set(template_ids) if template_ids is not None else None
    for a in registry.list_agents():
        if allowed is not None and a.template_id not in allowed:
            continue

        #   曾只接 READY — daemon 崩溃/重启后, 上次进程死亡时 status=running/waiting/paused
        #   的 agent 线程已随进程消亡, 状态却残留在 registry → 永不接管 → 该 agent 的
        #   human_request 永久 pending → 聊天视图无回复 (workflow 面板按 project 过滤仍能看到
        #   其他 agent 的回复, 观感 = "工作流看的到回复,对话看不到")。
        #   daemon 启动时非 created/terminated 状态全是陈旧残留 → 重置 READY 接管。
        st = getattr(a, "status", None)
        stv = getattr(st, "value", st)
        if st is not None and stv not in ("ready", "running", "waiting", "paused"):
            continue
        if stv != "ready":
            try:
                from src.agent.models import AgentStatus
                registry.transition(a.id, AgentStatus.READY)
            except Exception:
                continue

        key = _agent_loop_key(a)
        if key in seen:
            try:
                from src.agent.models import AgentStatus
                registry.transition(a.id, AgentStatus.TERMINATED)
            except ValueError:
                pass
            continue
        # engine_factory: 测试注入 FakeEngine (不耗 token); 默认 None → 真实 DeepSeek
        engine = engine_factory(a) if engine_factory is not None else None
        loop = build_agent_loop(a, bus, registry, frontend=frontend,
                                api_engine=engine, **_agent_loop_params(a))
        pool.submit(loop)
        seen.add(key)
    return pool



#   其余模板 (coding/research/experiment/reviewer/archiver) 全局复用 (委派链跨项目可达)
ISOLATED_TEMPLATES = {"main", "planner", "memory_manager"}


def _agent_loop_key(a: Any) -> tuple[str, str]:
    """: 同模板同项目 = 同一实体 (僵尸预防); 同模板不同项目 = 独立实体 (隔离)。"""
    return (getattr(a, "template_id", ""), getattr(a, "project", "") or "")


def _agent_loop_params(a: Any) -> dict:
    """: 单个 agent 的 loop 消费配置 — build_agent_pool 与 sync_agent_pool 共用。

    ev_types: main 只回人消息 (B6); 其他收人消息+委托+汇报+审批 (N3 排除 delta/工具
        进度等 display-only 事件 — 曾广播喂自己 LLM 无限循环)。
    project: 隔离模板按 agent.project 严格过滤 ('' 也传 → 全局实例只收框架级事件);
        worker 全局复用 → None (消费所有项目事件)。
    """
    ev_types: set[str] | None = None
    tgt_aliases: set[str] | None = None
    tpl = getattr(a, "template_id", None)

    #   worker 的 TASK_ESCALATED/TASK_PHASE_COMPLETE/AGENT_FAILED → 委托任务静默死亡
    #   (coding 升上来 main 无感知, 任务链断)。加 worker 协作状态事件, main 才能
    #   响应 escalate / 跟踪完成 / 处理失败。这些是 worker→manager 状态 (broadcast/
    #   target=main), 不会造成 main 自环。
    _COLLAB_STATUS = {"TASK_ESCALATED", "AGENT_FAILED", "TASK_PHASE_COMPLETE"}
    # ②b (2026-08-15 用户原则「谁发的 memory 谁收完成信息」): MEMORY_SUMMARY_ACK
    #   定向发给 memory 写入方 (source agent) — 加入所有 loop 过滤器让 sender 真正
    #   收到 (曾无过滤器 → 661 条 ACK 永久 pending); loop 侧 ACK-only 输入静默 ack
    #   不调 LLM (见 loop.py run_once), 无 API 成本。
    _MEMORY_ACK = {"MEMORY_SUMMARY_ACK"}
    if tpl == "main":
        ev_types = {"human_request", *_COLLAB_STATUS, *_MEMORY_ACK}
        tgt_aliases = {"main"}
    elif tpl == "memory_manager":

        #   曾只归 MemoryWritePipeline (consumer_id="memory_manager", 确定性写库),
        #   本 AgentLoop 过滤器没有它 → agent 上下文从来看不到记忆汇报, 无法应答。

        #   加入后: agent 收到每条汇报并简短确认 (模板指示), 流水线照常写库 —
        #   两者游标独立 (agent id=memory-manager_N ≠ pipeline consumer "memory_manager"),
        #   同一事件双方各自消费, 不互抢。

        #   ① 收条循环根源: AgentLoop 每收一条汇报调 LLM + report_result 发收条给
        #   main → 无限循环 (Session 膨胀 604KB → 400)。确认已由 pipeline 的
        #   MEMORY_SUMMARY_ACK 承担 ("谁发的谁收"), AgentLoop 不再应答汇报。
        #   ② 竞态: AgentLoop 静默 ack 会抢先置 done (游标快) → pipeline 读不到 →
        #   记忆不入库。汇报完全归 pipeline (确定性写库 + ACK), AgentLoop 只应答
        #   human_request (用户直接问记忆)。
        ev_types = {"human_request", "agent_delegate", "agent_report",
                    "approval", *_COLLAB_STATUS, *_MEMORY_ACK}
    elif tpl in ("research", "planner"):
        # 有子 worker 的 manager (research→sub_research, planner 也可 delegate_task) —
        # 也要看到它们的汇报/escalate/失败。

        #   worker 汇报 (TASK_PHASE_COMPLETE 域类型) 它收不到 (同 main 曾犯的错)。
        ev_types = {"human_request", "agent_delegate", "agent_report",
                    "approval", *_COLLAB_STATUS, *_MEMORY_ACK}
    else:

        #   别人的 tool_result 当新输入 → 无限循环输出。tool_result 是 display-only
        #   (直接写 done), 工具结果已由 InteractionLoop 内部喂给执行 agent。
        ev_types = {"human_request", "agent_delegate", "agent_report",
                    "approval", *_MEMORY_ACK}
    loop_project: str | None = None
    if getattr(a, "template_id", None) in ISOLATED_TEMPLATES:
        loop_project = getattr(a, "project", "") or ""
    return {"event_types": ev_types, "target_aliases": tgt_aliases,
            "project": loop_project}


def sync_agent_pool(pool: AgentThreadPool, bus: Any, registry: Any,
                    frontend: Any | None = None,
                    engine_factory: Any | None = None) -> int:
    """ (2026-08-10): 🔒 懒注册 agent 动态接管 — daemon 每 tick 调用。

    api_server 为项目 spawn 的 main/planner/memory_manager 在 daemon 启动后注册,
    启动时 build_agent_pool 已跑过 → 这里检测 registry 中 READY 且未被池接管
    (agent id 不在 pool.loops) 的 agent → build_agent_loop + submit。

    vs build_agent_pool (一次性全量): 这里只接新增, 不终止同模板重复 (终止由
    build_agent_pool 的 seen 去重 + _reap_terminated 负责)。
    返回新接入数。
    """
    from .agent.models import AgentStatus

    #   在 daemon 进程的 cache 里看不到 (跨进程) → 不接管 → 消息无人处理。
    #   _reap_terminated 每 10 tick 才 reload — 首次发消息要等 ~2s 才接管。
    #   这里先 reload (M7: skip_tokens 轻量) 保证本 tick 就能看到新注册 agent。
    try:
        registry.reload(skip_tokens=True)
    except Exception:
        pass
    # 🔒 根治 (2026-08-10, 用户反馈"创建第3个项目main不反应"): 先动态扩容 —
    #   常驻 loop 永不退出, 固定 max_workers 是治标。池容量跟随 READY agent 数,
    #   再补位 waiting, 新项目 agent 一定能接上线程。

    try:
        n_ready = sum(1 for a in registry.list_agents()
                      if getattr(getattr(a, "status", None), "value", None)
                      in (AgentStatus.READY.value, AgentStatus.RUNNING.value,
                          AgentStatus.WAITING.value, AgentStatus.PAUSED.value))
        pool.ensure_capacity(max(n_ready, 16))  # 保底容量 (全局 worker + 余量)
        pool._fill_from_waiting()
    except Exception:
        pass
    attached = 0
    # 已接管 id 集合 (loops 键 = agent_id; 等待队列也算已接管)
    with pool._lock:
        owned: set[str] = set(pool.loops.keys()) | set(pool._waiting.keys())
        # 已接管 key 集合 (template_id, project) — 同 key 不重复接 (保持唯一)
        owned_keys = {_agent_loop_key(getattr(loop, "agent", None))
                      for loop, _ in pool.loops.values()}
        owned_keys |= {_agent_loop_key(getattr(loop, "agent", None))
                       for loop, _ in pool._waiting.values()}
    for a in registry.list_agents():
        if a.id in owned:
            continue
        stv = getattr(getattr(a, "status", None), "value", None)

        #   曾只接 READY — daemon 崩溃/重启后, 陈旧 running/waiting/paused agent 永不
        #   接管 → human_request 永久 pending → 对话看不到回复。现在非终止状态都视为
        #   待接管: 真在跑的 loop 必在 owned (已跳过), 残留状态 → 重置 READY 接管。
        if stv not in (AgentStatus.READY.value, AgentStatus.RUNNING.value,
                       AgentStatus.WAITING.value, AgentStatus.PAUSED.value):
            continue
        if stv != AgentStatus.READY.value:
            try:
                registry.transition(a.id, AgentStatus.READY)
            except Exception:
                continue  # 状态机不允许 (竞态) → 本轮跳过
        if _agent_loop_key(a) in owned_keys:
            continue
        engine = engine_factory(a) if engine_factory is not None else None
        loop = build_agent_loop(a, bus, registry, frontend=frontend,
                                api_engine=engine, **_agent_loop_params(a))
        pool.submit(loop)
        attached += 1
        owned.add(a.id)
        owned_keys.add(_agent_loop_key(a))
    if attached:
        import logging
        logging.getLogger("daemon").info("sync_agent_pool: 新接入 %d 个 agent (懒注册接管)", attached)
    return attached


def _load_daemon_config() -> dict:
    """TM-1 (2026-08-05): 周期维护间隔从 config/daemon.yaml 加载 (25  A 类参数化)。

    曾硬编码在 daemon.py; yaml 缺失/损坏 → 回落默认值 (不影响 daemon 启动)。
    """
    from pathlib import Path
    import os
    cfg_path = os.environ.get("DAEMON_CONFIG") or Path(__file__).resolve().parents[1] / "config" / "daemon.yaml"
    defaults = {
        "poll_interval": 0.2,
        "cleanup_every": 600,
        "purge_done_after_s": 3600,
        "sweep_stale_cursor_after_s": 3600,
    }
    try:
        import yaml
        with open(cfg_path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        for k in defaults:
            if k in data and data[k] is not None:
                defaults[k] = data[k]
    except Exception:
        pass  # yaml 缺失/解析失败 → 默认
    return defaults


class EventBusDaemon:
    """事件循环 daemon — 反复驱动 Scheduler + 写锁 pipeline。

    Args:
        runtime: AgentRuntime（Scheduler）
        pipelines: 写锁 pipeline 列表（MemoryWritePipeline 等）
        poll_interval: 空闲轮询间隔秒数（有活时连轴转，不 sleep）
        stop_event: threading.Event — set() 后下一轮退出（None = 无限跑，Ctrl+C 停）
    """

    def __init__(self, runtime: AgentRuntime, pipelines: list[Any] | None = None,
                 poll_interval: float | None = None, stop_event: threading.Event | None = None,
                 registry=None, cleanup_every: int | None = None,
                 purge_done_after_s: int | None = None,
                 sweep_stale_cursor_after_s: int | None = None,
                 agent_pool: AgentThreadPool | None = None,
                 frontend: Any | None = None):
        """registry + cleanup_every: T7 (2026-08-04 echo 测试实测) — registry 累积几十个
        历史 worker（audit_w/d 等临时评审员）从未清理。每隔 cleanup_every 轮 tick 调一次

        TM-1 (2026-08-05): poll/cleanup/purge/sweep 间隔从 config/daemon.yaml 取 (参数覆盖)。
        agent_pool (N6): 可选 Agent 线程池 — 每 tick monitor() 崩溃重启。

        项目隔离 agent 由 sync_agent_pool 接到线程池 (build_agent_loop 需要 frontend)。"""
        cfg = _load_daemon_config()
        self.runtime = runtime
        self.pipelines = list(pipelines or [])
        self.poll_interval = max(0.05, poll_interval if poll_interval is not None else cfg["poll_interval"])
        self._stop = stop_event
        self._registry = registry
        self._bus = getattr(runtime, "bus", None)  # 42 P5-2: 孤儿事件清扫
        self._cleanup_every = max(1, cleanup_every if cleanup_every is not None else cfg["cleanup_every"])
        self._purge_done_after_s = purge_done_after_s if purge_done_after_s is not None else cfg["purge_done_after_s"]
        self._sweep_stale_cursor_after_s = (
            sweep_stale_cursor_after_s if sweep_stale_cursor_after_s is not None else cfg["sweep_stale_cursor_after_s"])
        self._ticks = 0
        self.agent_pool = agent_pool
        self._frontend = frontend
        # P2 (2026-08-15): 全局 worker 自动复活节流历史 {role: [monotonic 时间戳]}
        self._revive_history: dict[str, list[float]] = {}

    # ── 事件循环 ──────────────────────────────────────────

    def run(self) -> int:
        """驱动事件循环直到 stop_event 被 set。返回累计处理事件数。

        有活时连轴转（handled > 0 → 不 sleep，快速排空队列）；

        """
        # P3-7 (2026-08-06): 不再启动即 sweep — 消费者注册前 sweep_orphans 会把停机期
        #   积累的定向事件（组名 target）误判孤儿清掉。首次 sweep 延后到首轮 cleanup_tick
        #   （此时消费者已注册，agent_resolver 也能正确解析组名）。
        total = 0
        while not self._is_stopped():
            handled = self._tick()
            total += handled
            # N6: Agent 线程池监控 — 崩溃重启 (每 tick)
            self._monitor_agent_pool()
            # T7: 周期性清理 Temporary Pool（评审小组用完即杀），防 registry 脏数据累积
            self._ticks += 1

            #   曾 87 秒 5000+ 事件 + 1000 万 token 损失 (tool_result 广播循环)。
            #   超阈值 → ERROR 告警, 不自动熔断 (避免误伤正常多 agent 协作), 但可观测。
            if self._ticks % 300 == 0 and self._bus is not None:
                try:
                    storm = self._bus.count_events_since(60)
                    if storm > 3000:
                        import logging
                        logging.getLogger("daemon").error(
                            "⚠️ 事件风暴检测: 60 秒内 %d 条新事件 — 疑似 agent 无限循环, "
                            "请检查 tool/delta 广播消费与 ev_types 配置!", storm)
                except Exception:
                    pass

            #   每 10 tick (≈2s 空闲) reload registry (跨进程看到 api_server 的 TERMINATED) + cancel。
            if self._ticks % 10 == 0:
                self._reap_terminated()
                # P2 (2026-08-15): 全局 worker 被终止 → 自动重建 (节流), 防委派链死锁
                self._revive_global_workers()
            if self._ticks % self._cleanup_every == 0:
                if self._registry is not None:
                    try:
                        self._registry.cleanup_temporary()
                    except Exception:
                        pass
                    # K-2 (2026-08-05): 真杀 — 取消 TERMINATED agent 的进行中执行
                    try:
                        ex = getattr(self.runtime, "executor", None)
                        if ex is not None:
                            ex.cancel_terminated(self._registry)
                    except Exception:
                        pass
                # 42 P5-2: 清扫 target 直连但无消费者的孤儿事件（ACK 发给已下线 agent）
                if self._bus is not None:
                    try:
                        # P5-22: 先清死游标, sweep_orphans 才能清扫其 target 事件
                        self._bus.sweep_stale_cursors(older_than_s=self._sweep_stale_cursor_after_s)
                        self._bus.sweep_orphans()
                    except Exception:
                        pass
                    # 42 P5-18: 清理已终结的旧事件 (done/failed > 阈值), 防事件表无限膨胀
                    try:
                        self._bus.purge_done(older_than_s=self._purge_done_after_s, vacuum=True)
                    except Exception:
                        pass

                    try:
                        self._bus.purge_transient(keep_recent=5000, vacuum=True)
                    except Exception:
                        pass
            if handled == 0:
                time.sleep(self.poll_interval)
        return total

    def _monitor_agent_pool(self) -> None:
        """N6: Agent 线程池崩溃重启监控 +  abort 转发 — 单 tick 一次。"""
        if self.agent_pool is None:
            return
        try:

            #   直接调 agent_pool.preempt() 中断阻塞中的 API 调用。
            #   api_server 发 abort → bus → AgentLoop 在 run_once 才读到 (API 阻塞中=读不到)
            #   → daemon 主循环独立线程扫描 bus → 找到 pending preempt → 直接中断。
            self._forward_preempt_events()
            self.agent_pool.monitor()

            #   spawn 的 main/planner/memory_manager 在 daemon 启动后才注册,
            #   build_agent_pool 已跑过 → 每 tick 检测新 READY agent 接入线程池。
            if self._registry is not None and self._bus is not None:
                sync_agent_pool(self.agent_pool, self._bus, self._registry,
                                frontend=self._frontend)
        except Exception:
            import logging
            logging.getLogger("daemon").exception("agent_pool.monitor 异常 — 本轮跳过")

    def _forward_preempt_events(self) -> None:
        """: 扫描 bus 中 pending 的 preempt 事件 → 直调 agent_pool.preempt()。

        解决 abort 走 bus 路径在 AgentLoop API 阻塞中无法被消费的问题。

        → preempt 事件 (最新发布, 高 id) 永远扫不到。现用 find_pending_preempt()
        精准查询 type='preempt' AND status='pending', ORDER BY id DESC。
        """
        if self._bus is None or self.agent_pool is None:
            return
        import logging
        log = logging.getLogger("daemon")
        try:
            preempt_evts = self._bus.find_pending_preempt()
            if not preempt_evts:
                return
            for evt in preempt_evts:
                target = getattr(evt, "target", "")
                if not target:
                    continue
                # 通过 agent_resolver 解析组名 → agent instance id
                resolver = getattr(self._bus, "_agent_resolver", None)
                agent_id = target
                if resolver is not None:
                    try:
                        resolved = resolver(target)
                        if resolved is not None:
                            agent_id = getattr(resolved, "id", target)
                    except Exception:
                        pass
                log.info(" abort: event=%s target=%s → agent=%s",
                         getattr(evt, "id", "?"), target, agent_id)
                self.agent_pool.preempt(agent_id)
                # 标记 done — 处理完不再重复触发
                try:
                    self._bus.discard_event(evt.id)
                except Exception:
                    pass
        except Exception:
            log.exception("_forward_preempt_events 异常 — 本轮跳过")

    def _reap_terminated(self) -> None:
        """ FIX-2 实时真杀 (2026-08-05 用户指出延迟 5-10min): 每 ~10 tick 调一次。

        terminate 端点在 api_server 进程只改 registry 状态 (跨进程取不到 daemon executor);
        本方法在 daemon 侧 reload registry (看到 api_server 写入的 TERMINATED) → cancel_terminated
        → Popen.kill 已起跑 Codex 进程。曾只在 600 tick 维护块里 cancel (延迟 5-10 分钟)。


        registry 状态，AgentLoop 的 stop_event 未设置 → agent 线程继续 drain Group Bus 跑推理。
        现在也调用 agent_pool.preempt() 停止对应 loop。
        """
        if self._registry is None:
            return
        try:
            # M7: skip_tokens=True — 每 10 tick 高频调用, 跳过全量 token 回填 (幂等但无意义写放大)
            self._registry.reload(skip_tokens=True)  # 跨进程可见性 (api_server terminate 写入)
            ex = getattr(self.runtime, "executor", None)
            if ex is not None:
                ex.cancel_terminated(self._registry)
            # H1+P2 (2026-08-06): 停对应 AgentLoop 主循环 — preempt 中断当前推理 +
            #   stop_agent 永久停止 loop (曾只 preempt → stop_signal 被 clear → 僵尸线程)
            if self.agent_pool is not None:
                try:
                    from src.agent.models import AgentStatus
                    for a in self._registry.list_agents():
                        if a.status == AgentStatus.TERMINATED:
                            self.agent_pool.preempt(a.id)
                            self.agent_pool.stop_agent(a.id)
                except Exception:
                    pass
        except Exception:
            pass

    def _revive_global_workers(self) -> None:
        """P2 (2026-08-15): 全局 worker (coding:g 等) TERMINATED → 自动重建。

        系统级资源由 daemon 保证存在 (main 无 spawn 工具, 设计如此) — 修复
        main 误杀 worker 后委派链死锁。节流防崩溃循环 (见 revive_global_workers)。
        """
        if self._registry is None:
            return
        try:
            self._registry.reload(skip_tokens=True)  # 跨进程看到 api_server 的 TERMINATED
            revived = revive_global_workers(self._registry, history=self._revive_history)
            if revived:
                import logging
                logging.getLogger("daemon").info("自动复活全局 worker %d 个", revived)
        except Exception:
            import logging
            logging.getLogger("daemon").exception("_revive_global_workers 异常 — 本轮跳过")

    def _tick(self) -> int:
        """一轮: scheduler.step() + 各 pipeline.drain()。返回本轮处理数。


           也可能抛; 单轮异常绝不能让 daemon 进程死 (曾 _tick 无保护 → 协作执行阶段整进程宕机)。
        """
        handled = 0
        try:
            handled += self.runtime.step()
        except Exception:
            import logging
            logging.getLogger("daemon").exception("runtime.step 异常 — 本轮跳过")
        for pipe in self.pipelines:
            try:
                handled += pipe.drain()
            except Exception:
                import logging
                logging.getLogger("daemon").exception("pipeline.drain 异常 (%s) — 本轮跳过", pipe)
        return handled

    def _is_stopped(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def stop(self) -> None:
        """请求停止（线程安全的 stop_event）+ 停 Agent 线程池。"""
        if self._stop is not None:
            self._stop.set()
        if self.agent_pool is not None:
            self.agent_pool.stop_all()

    def run_until(self, seconds: float) -> int:
        """跑固定时长后自动停（测试/一次性巡检用）。"""
        deadline = time.monotonic() + seconds
        total = 0
        while not self._is_stopped():
            if time.monotonic() >= deadline:
                break
            handled = self._tick()
            total += handled
            if handled == 0:
                time.sleep(self.poll_interval)
        return total


def build_default_daemon(
    bus: IEventBus,
    registry,
    manager,
    *,
    pending_root: str | Path = "state/pending_reviews",
    repo_root: str | Path | None = None,
    ensure_agents: bool = True,
    executor=None,
    include_radar: bool = False,
    include_collaboration: bool = False,
    schedule=None,
    agent_loops: list[str] | None = None,
    frontend=None,
) -> EventBusDaemon:
    """接线默认 daemon: Scheduler + Memory 写锁（含 Git 写锁）[+ Radar 双频]。

    从 bus/registry/memory manager 构建完整事件循环，供 daemon 线程 / 一次性巡检使用。

    ensure_agents=True 时先引导注册分层 core agents（分层 agent 架构通电：
    无 agent 注册 → Scheduler 的 capability 路由/评审小组/spawn worker 全无对象可操作）。
    executor: 外部 agent 任务执行器（可选）。传入后 TASK_CREATED spawn 出的
    worker 会真正被交给外部 agent 干活（执行回路补齐）。
    include_radar: True 时追加 RadarSchedule pipeline（周一周报 / 1号月报，
    38 A3 双频调度落地）。默认 False — 避免测试/巡检误触发真实 arxiv 拉取。
    """
    from pathlib import Path as _P

    from .agent.models import AgentStatus
    from .agent.review import ReviewPanel, build_reasoner
    from .events.memory_write_lock import MemoryWritePipeline

    if ensure_agents:
        ensure_core_agents(registry)

    # 42 P5-15 (2026-08-04): 统一 state 目录基于 repo_root resolve — 曾相对 CWD
    #   （daemon 换 CWD 启动 → 与 api_server 的绝对路径读写不同目录 → 双实例竞态）。
    base = _P(repo_root).resolve() if repo_root else _P.cwd()
    pipe = MemoryWritePipeline(manager, bus, pending_root=_P(pending_root)
                               if _P(pending_root).is_absolute()
                               else base / pending_root,
                               repo_root=repo_root)

    # 42 P5-9 (2026-08-04): consumer_id 用独立 "git-commit"（不能与编排器共享 "main"）—
    #   git 写锁是 main 的 commit 执行者，但要独立游标，避免 consume 广播时越过
    #   编排器该收的事件。capability=commit 仍定向路由到它，commit 负责人语义不变。
    from .events.git_commit_lock import GitCommitPipeline
    git_pipe = GitCommitPipeline(bus, consumer_id="git-commit", repo_root=repo_root)
    # 评审 reasoner: DeepSeek 可用 → LLM 版（无 key/失败自动回退确定性）(38 A5)
    # 42 P5-16 (2026-08-04): 必须传 kb_loader — 曾只传 reasoner, run_panel 里
    #   kb = self.kb_loader(request) if self.kb_loader else [] → kb 恒空 → 评审基于空知识,
    #   citation 恒空, LLM 全员机械 reject (P5-3/P5-7 真正根因)。
    from .agent.review import load_kb_from_path
    panel = ReviewPanel(registry, bus, reasoner=build_reasoner(),
                        kb_loader=lambda req: load_kb_from_path(manager.base_path))

    # 路由 (task_value→tier) 与 rate limit 上报共享状态 (38 审计 #5 model_hint 修复)
    from .agent.cost_router import CostRouter
    cost_router = CostRouter()
    if executor is not None and not hasattr(executor, "cost_router"):
        executor.cost_router = cost_router
    runtime = AgentRuntime(bus, registry, panel, executor=executor,
                           cost_router=cost_router)
    pipelines: list[Any] = [pipe, git_pipe]

    #   不传 schedule → 不接 (行为不变); Radar 经 include_radar 单独接入。
    if schedule is not None:
        pipelines.append(schedule)
    if include_radar:
        from .research_radar.scheduler import RadarSchedule
        pipelines.append(RadarSchedule())
    if include_collaboration:
        # 39 多 Agent 协作编排器 — main 专属 pipeline（默认关，生产 main() 开启）
        from .agent.collaboration import CollaborationOrchestrator
        from .agent.planner import PlannerPipeline

        #    TASK_CONFIRMED/GIT_COMMIT_DONE 的 consumer 都是 main）。此前 git_pipe 独占
        #    "main" 时编排器被迫用 "orchestrator" → PLAN_READY(target=main) 路由失配,
        #    GIT_COMMIT_DONE 也回不到编排器。现在 git_pipe 已独立 "git-commit",
        #    "main" 游标完全归编排器 — 事件路由与 29 契约对齐。
        # 42 P5-15: state_dir/archive_dir 基于 repo_root resolve — 与 api_server 的
        #   绝对路径读写同一目录（曾缺省 → 相对 CWD, 双实例可能读写不同目录）。
        orch = CollaborationOrchestrator(bus, registry, consumer_id="main",
                                         state_dir=base / "state" / "collab_state",
                                         archive_dir=base / "state" / "collab_archive")

        try:
            orch.recover()
        except Exception:
            pass
        pipelines.append(orch)
        # 42 P1-1/P1-2: planner 是真实管理层 — COLLAB_STARTED → 分解 → PLAN_READY
        pipelines.append(PlannerPipeline(bus))
    # T7: registry 传入 daemon — 定期 cleanup_temporary() 防临时评审员累积
    # v2.0 生产接线 (N8 收尾): agent_loops 指定模板 → AgentThreadPool 驱动 AgentLoop。
    #   人消息 → Group Bus → AgentLoop (真实 DeepSeek) → 回复。TaskExecutor 保留协作链。
    # P0 (2026-08-07): 曾 `if agent_loops:` — None 是 falsy → agent_loops=None (自动发现)
    #   时跳过 build_agent_pool → 所有 AgentLoop 不创建 → 人消息永久无回复。
    #   修复: None=自动发现全部, list=指定模板, False=不建池。
    agent_pool = None
    if agent_loops is not False:
        template_ids = agent_loops if isinstance(agent_loops, list) else None
        agent_pool = build_agent_pool(bus, registry, template_ids=template_ids,
                                      frontend=frontend)

    return EventBusDaemon(runtime, pipelines=pipelines, registry=registry,
                          agent_pool=agent_pool, frontend=frontend)


# P2 (2026-08-15): 全局 worker 规格 — 系统级资源, 由 daemon 保证存在 (main 无 spawn 工具, 设计如此)
GLOBAL_WORKER_SPECS: list[tuple[str, str, str]] = [
    ("coding", "代码手", "main"),
    ("research", "调研员", "main"),
    ("experiment", "实验监控", "main"),
]
# P2: 自动复活节流 — 窗口内每角色最多重建次数 (防崩溃循环炸 registry)
REVIVE_WINDOW_S = 600.0
REVIVE_MAX_PER_WINDOW = 3


def revive_global_workers(registry, history: dict[str, list[float]] | None = None,
                          now: float | None = None) -> int:
    """P2 (2026-08-15): daemon 自动重建被终止的全局 worker (coding:g 等)。

    背景 (10_TODO P2 事故): main 排查时误杀 coding:g → TERMINATED 是终态
    (状态机无迁出) + main 无 spawn 工具 → 全局 worker 永不复活, 委派链死锁。

    修复: 规范全局实例 {role}:g 处于 TERMINATED → delete + 重新 spawn
    (next_agent_id 会重新生成规范 id) + 置 READY → sync_agent_pool 接管。
    节流: 每角色窗口内最多 REVIVE_MAX_PER_WINDOW 次; 超限停止并 ERROR 告警
    (疑似崩溃循环, 人工介入)。只复活规范实例 (coding:g), 不碰 g2/项目/临时。
    返回复活数。
    """
    from .agent.models import AgentStatus
    import logging
    log = logging.getLogger("daemon")
    if now is None:
        now = time.monotonic()
    revived = 0
    for template_id, name, manager_id in GLOBAL_WORKER_SPECS:
        canonical = f"{template_id}:g"
        try:
            agent = registry.get(canonical)
        except Exception:
            agent = None
        if agent is None or agent.status != AgentStatus.TERMINATED:
            continue
        # 节流检查
        if history is not None:
            stamps = [t for t in history.get(template_id, []) if now - t < REVIVE_WINDOW_S]
            if len(stamps) >= REVIVE_MAX_PER_WINDOW:
                log.error(
                    "全局 worker %s 在 %.0fs 内已复活 %d 次 — 停止自动复活, 疑似崩溃循环, 请人工介入",
                    canonical, REVIVE_WINDOW_S, len(stamps))
                history[template_id] = stamps
                continue
            stamps.append(now)
            history[template_id] = stamps
        try:
            registry.delete_agent(canonical)
            fresh = registry.spawn_worker(template_id, name, manager_id=manager_id)
            registry.transition(fresh.id, AgentStatus.READY)
            log.info("全局 worker %s 自动复活 (TERMINATED → 重建 %s READY)", canonical, fresh.id)
            revived += 1
        except Exception:
            log.exception("全局 worker %s 自动复活失败", canonical)
    return revived


def ensure_core_agents(registry) -> None:
    """引导注册分层 core agents（21  三池）— 幂等，Registry 已有则跳过。


    全局 main/planner/memory_manager **不再引导注册** — 实体隔离后每项目一个实例
    (懒注册), 全局三件套是 Agent 树混淆源 + 消息掉虚空源。只引导全局 worker
    (coding/research/experiment — 用户折中方案保留的可复用全局 agent)。

    Worker（Main spawn 的长期角色）: coding 代码手 / research 调研员 / experiment 实验监控

    全部置 READY — 让 capability 路由（TRAIN_COMPLETE→experiment_agent）、
    评审小组（spawn_temporary）、Scheduler（spawn_worker）有对象可操作。
    """
    from .agent.models import AgentStatus

    for template_id, name, manager_id in GLOBAL_WORKER_SPECS:
        agent = _find_agent(registry, template_id, name)
        if agent is None:
            # P2 (2026-08-15): 先清 terminated 的规范全局实例 — 曾 _find_agent 跳过
            #   terminated → spawn 生成 coding:g2 孤儿 (next_agent_id 冲突规避),
            #   委派寻址歧义。先删旧再 spawn → 拿回规范 id {role}:g。
            for a in registry.list_agents():
                if (a.template_id == template_id
                        and not getattr(a, "project", "")
                        and a.status == AgentStatus.TERMINATED
                        and a.id == f"{template_id}:g"):
                    try:
                        registry.delete_agent(a.id)
                    except Exception:
                        pass
            agent = registry.spawn_worker(template_id, name, manager_id=manager_id)
        if agent.status != AgentStatus.READY:
            try:
                registry.transition(agent.id, AgentStatus.READY)
            except ValueError:
                pass


def _find_agent(registry, template_id: str, name: str):
    """按 template_id+name 找已有 agent（幂等引导 — 重启 daemon 不重复注册）。

    B1/B2 (2026-08-06): 跳过 TERMINATED 死 agent — 曾返回 terminated 的 research_1
    等 → transition(READY) 非法迁移静默失败 → 该组永远没有 READY manager,
    build_agent_pool 只接 READY → research 组无人消费 Group Bus → 消息发出去没回复。
    """
    from .agent.models import AgentStatus
    for a in registry.list_agents():
        if a.status == AgentStatus.TERMINATED:
            continue
        if a.template_id == template_id and a.name == name:
            return a
    return None


def _resolve_bus_agent(registry, aid: str):
    """B10 (2026-08-06): bus agent_resolver — agent id 或组名 → agent 对象。

    优先精确 id (registry.get), 再按 template_id 找该组第一个非 TERMINATED 的
    READY manager (组名 "coding" → coding_1)。供 _routing_match 组名解析 +
    _enforce_cross_group 控制校验 (target 是组名时解析其 manager)。
    """
    try:
        a = registry.get(aid)
        if a is not None:
            return a
        for ag in registry.list_agents():
            if ag.template_id == aid:
                stv = getattr(getattr(ag, "status", None), "value", None)
                if stv in ("ready", "running"):
                    return ag
    except Exception:
        pass
    return None


def _setup_daemon_logging(state_dir: Any) -> None:
    """R11 (2026-08-07): 同时写 state/daemon.log + stderr — 崩溃后日志可查。

    格式: [2026-08-07 03:30:00] daemon INFO EventBus daemon 启动 — bus=...
    不覆写标准库 root logger (不干扰 api_server 的日志)。
    """
    import logging
    from pathlib import Path
    log_path = Path(state_dir) / "daemon.log"
    handler = logging.FileHandler(str(log_path), encoding="utf-8", delay=True)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"))
    # 同时打到 stderr (bat 重定向到 daemon_out.log / daemon_err.log 兜底)
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.setFormatter(logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"))
    pkg_logger = logging.getLogger("daemon")
    pkg_logger.setLevel(logging.DEBUG)
    pkg_logger.addHandler(handler)
    pkg_logger.addHandler(stderr_handler)
    # 也捕获 src 下其他 logger (agent, events, etc.) — propagate 到 root 再进文件
    root_logger = logging.getLogger("src")
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)


def _acquire_singleton(lock_path):
    """单例守护 (42 P5-25, 2026-08-05): 防止双 daemon 并发共享事件库/游标。

    机制: 锁定 `state/daemon.lock` 一个字节 — Windows `msvcrt.locking`(非阻塞) /
    POSIX `fcntl.flock`(LOCK_EX|LOCK_NB)。拿不到锁 → 已有实例 → 返回 None。


    → Windows ERROR_LOCK_VIOLATION → read 返回空。修复: 锁与数据彻底分离 —
    daemon.lock 只做互斥锁 (不读), PID 独立写到 daemon.pid 供 health endpoint 读取。
    """
    from pathlib import Path as _P
    lock_path = _P(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "w", encoding="utf-8")
    try:
        fh.write("LOCKED")  # 占位内容 — 让文件有字节可锁 (空文件 msvcrt.locking 可能失败)
        fh.flush()
        if os.name == "nt":
            import msvcrt
            # 锁字节 0 — 纯互斥, 外部不应读取此文件
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 6)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except (OSError, IOError):
        fh.close()
        return None


def _write_pid_file(state_dir: Any) -> None:
    """R12: 写 PID 到 daemon.pid — 与 daemon.lock 分离, 不加锁, 供 health endpoint 读取。"""
    from pathlib import Path
    pid_path = Path(state_dir) / "daemon.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")


def main() -> int:
    """CLI: python -m src.daemon — 从默认状态目录起一个本地事件循环，Ctrl+C 停止。

    生产接入点（OpenCode Plugin 的 idle hook 或独立线程）应直接用
    build_default_daemon() / EventBusDaemon — 本 main 只是让 daemon 可独立启动验证。
    """
    from pathlib import Path as _P

    from .agent.registry import AgentRegistry
    from .events.sqlite_bus import SQLiteEventBus
    from .memory.memory_manager import MemoryManager
    from .worker.task_executor import TaskExecutor

    # P3-10 (2026-08-06): 曾 _P("state") CWD 相对 — 换 CWD 启动读写错目录。
    state = PROJECT_ROOT / "state"


    #   就丢失所有崩溃痕迹。现同时写 state/daemon_out.log (INFO+) 和 state/daemon_err.log
    #   (WARNING+), bat 文件也重定向 stdout/stderr 到同名文件兜底。
    state.mkdir(parents=True, exist_ok=True)
    _setup_daemon_logging(state)

    # P1 (2026-08-14): usage 四桶统计 — 载入历史累计 (跨重启保留命中率统计)
    try:
        from .deepseek import usage_stats
        usage_stats.set_state_dir(state)
        usage_stats.load()
    except Exception:
        pass

    # 42 P5-25 (2026-08-05): 单例守护 — 锁文件持有到进程退出
    lock_fh = _acquire_singleton(state / "daemon.lock")
    if lock_fh is None:
        print("已有 daemon 实例运行 (state/daemon.lock 被占用) — 本实例退出",
              file=sys.stderr)
        return 2
    # R12: 写 PID 到独立文件 (与锁分离, 供 health endpoint 读取)
    _write_pid_file(state)


    #   曾用 agents.db 导致 daemon 与 api_server 各持一个空库, 引导注册/spawn 不同步)
    registry = AgentRegistry(db_path=state / "agent_registry.db",
                             checkpoint_root=state / "checkpoints")
    # B10 (2026-08-06): bus 接 agent_resolver — 组名 target ("coding"/"research")
    #   解析到该组 READY manager (coding_1) — 消息不再因精确字符串失配被跳过。
    #   registry 先建, resolver 惰性闭包引用。
    bus = SQLiteEventBus(state / "event_bus.db",
                         agent_resolver=lambda aid: _resolve_bus_agent(registry, aid))
    # 42 P5-19 (2026-08-04): Memory 主库统一为 memory/ — 曾写 state/memory/（孤儿库）
    #   → daemon 写入的经验前端 /api/memory/* 看不到, 三处路径撕裂 (memory vs state/memory)。
    #   现在 daemon / api_server / task_executor 全走 PROJECT_ROOT/memory。
    manager = MemoryManager(base_path=str(PROJECT_ROOT / "memory"))
    # 执行回路: spawn 出的 worker → 外部 agent (Codex) 真正干活 (TASK_CREATED 协作链)
    executor = TaskExecutor(project_root=PROJECT_ROOT)
    # v2.0 生产接线: main/coding/research/experiment 组 AgentLoop (人消息 → Group Bus →
    #   推理 → 回复)。B6: main 入列 — 消费身份 main_1 (独立游标), 编排器仍占 "main"。
    #   TaskExecutor 保留 — 两条链并存。
    #   P0 (2026-08-07): planner + memory_manager 补入 — 曾无 AgentLoop, 消息永久 pending
    #   → 前端 inFlightCount 永不归零 → thinking 永久旋转。
    daemon = build_default_daemon(bus, registry, manager, repo_root=PROJECT_ROOT,
                                  executor=executor, include_radar=True,
                                  include_collaboration=True,
                                  agent_loops=None)  # None = 全部 ready agent 自动接管
    print(f"EventBus daemon 启动 — bus={bus.db_path}, poll={daemon.poll_interval}s (Ctrl+C 停止)")
    try:
        return daemon.run()
    except KeyboardInterrupt:
        print("\ndaemon 停止")
        return 0
    finally:

        #   依次: 停事件循环 (stop_event + agent_pool.stop_all) → 等待 loop 线程退出

        #   释放单例锁文件 (最后)。
        try:
            daemon.stop()
        except Exception:
            pass
        try:
            ap = getattr(daemon, "agent_pool", None)
            if ap is not None:
                ap.shutdown()

                #   不等待就释放 daemon.lock → 新 daemon 与旧线程双消费同一 group_bus。
                ap.wait_all(timeout=8.0)
        except Exception:
            pass
        try:
            executor.shutdown()
        except Exception:
            pass
        try:
            lock_fh.close()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
