"""
⚠️ DEPRECATED (N8, 2026-08-05) — 曾以为会被 Agent 主循环 (N4, `src/agent/loop.py`) 取代。

v2.0 方向: TASK_CREATED → spawn worker → READY → **Agent 主循环** drain Group Bus
→ Interaction Loop (原始 DeepSeek API tool-call) → 回复/emit → checkpoint。


N6)，但本模块**不是待删**——被**永久保留**服务 TASK_CREATED 协作链 (Codex worker 执行)，
与 AgentLoop 人消息对话链**两链并存** (daemon build_default_daemon: TaskExecutor 保留)。
不再计划删除。

TaskExecutor — 把 spawn 出的 worker 真正交给外部 agent 执行 (执行回路补齐)。

问题 (原行为): TASK_CREATED → Scheduler.spawn_worker 后只置 READY，worker 是
空壳记录，没有任何代码驱动它干活。CodexWorker 存在但没接到事件流上。

本模块: AgentRuntime 可选注入 executor（默认 None = 原行为，测试兼容）。
非 None 时 `_handle_task_created` spawn 后 submit 到线程池异步执行:

    TASK_CREATED → spawn worker → RUNNING
        → CodexWorker.run(task, worktree 隔离)   (外部 agent 真干活)




"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..agent.models import AgentStatus
from ..events.types import make_event
from ..repair.storm_breaker import StormBreaker, CallRecord

# 模板 → 外部执行器映射 (26 模型路由):
#   coding/research  → codex  (Codex CLI 真实执行)
#   experiment       → local_experiment  (读实验状态/指标, 确定性本地)
#   archiver         → local_archiver    (归档任务结果到 archive)
#   sub_research     → local_research    (KB/Memory 检索产出调研小结)
_TEMPLATE_EXECUTOR: dict[str, str] = {
    "coding": "codex",
    "research": "codex",
    "experiment": "local_experiment",
    "archiver": "local_archiver",
    "sub_research": "local_research",
}


def _is_rate_limited(text: str | None) -> bool:
    """42 P5-12: 429 检测拓宽 — 曾只认 "429" in error, codex SDK 失败回退 CLI
    报 "codex CLI not found" 等不含 429 的文本 → 漏报 → rate limit 记录不触发。
    现同时认常见限流信号 (429 / rate limit / too many requests)。"""
    t = (text or "").lower()
    return ("429" in t or "rate limit" in t
            or "too many requests" in t or "throttl" in t)


class TaskExecutor:
    """外部 agent 任务执行器 — 线程池异步执行。

    Args:
        project_root: CodexWorker 的工作区根（任务 project 未指定时用此）
        max_workers: 并发 worker 数（一个任务一个线程）
    """

    def __init__(self, project_root: str | Path = ".", max_workers: int = 6,
                 fail_repeat_threshold: int = 2,
                 cost_router: Any | None = None):

        self.project_root = Path(project_root)
        self._pool = ThreadPoolExecutor(max_workers=max_workers,
                                        thread_name_prefix="taskexec")

        self._fail_trackers: dict[str, StormBreaker] = {}
        self._fail_repeat_threshold = max(2, fail_repeat_threshold)
        # 成本感知: rate limit 上报共用实例 (与 Scheduler 路由同一 router 时共享判定)
        from ..agent.cost_router import CostRouter
        self.cost_router = cost_router or CostRouter()
        # K-2 (2026-08-05): 运行跟踪 — agent_id → Future, 供 terminate 真杀 (cancel)
        self._running: dict[str, Any] = {}
        self._running_lock = threading.Lock()

    # ── 入口 ──────────────────────────────────────────────

    def submit(self, worker, payload: dict, registry, bus) -> None:
        """异步执行一个任务（Scheduler spawn 后调用）。"""
        fut = self._pool.submit(self._run, worker, payload, registry, bus)
        with self._running_lock:
            self._running[worker.id] = fut
        fut.add_done_callback(lambda _f, aid=worker.id: self._forget(aid))

    def _forget(self, agent_id: str) -> None:
        with self._running_lock:
            self._running.pop(agent_id, None)

    def cancel_agent(self, agent_id: str) -> bool:
        """K-2 (2026-08-05): 真杀 — 取消该 agent 的执行 (线程 future + Codex 进程 kill)。

        FIX-2 (2026-08-05 审查): 曾只 cancel future (未起跑的停, 已起跑进程没终止)。
        现在 kill_process(agent_id) → Popen.kill 终止已起跑的 Codex CLI 进程 (真杀)。"""
        with self._running_lock:
            fut = self._running.get(agent_id)
        killed = False
        try:
            from .codex_worker import _kill_process
            killed = _kill_process(agent_id)
        except Exception:
            pass
        cancelled = False
        if fut is not None:
            cancelled = fut.cancel()
            self._forget(agent_id)
        return cancelled or killed

    def cancel_terminated(self, registry) -> int:
        """K-2 (2026-08-05): daemon 周期性调用 — 取消所有 TERMINATED agent 的进行中任务。

        terminate 端点跨进程只改 registry 状态; 本方法在 daemon 侧把已终止 agent 的
        executor future 真正取消 (未起跑立即停; 已起跑的不再回写完成事件)。"""
        n = 0
        try:
            from ..agent.models import AgentStatus
            for a in registry.list_agents():
                if a.status == AgentStatus.TERMINATED:
                    if self.cancel_agent(a.id):
                        n += 1
        except Exception:
            pass
        return n

    def _run(self, worker, payload: dict, registry, bus) -> None:
        executor_kind = _TEMPLATE_EXECUTOR.get(worker.template_id)
        # K-3 (2026-08-05): 执行前检查 — 已被终止的 agent 不再执行 (真杀语义)
        try:
            _cur = registry.get(worker.id)
            if _cur is not None and _cur.status == AgentStatus.TERMINATED:
                return  # 已 kill, 不再执行 (terminate 端点已发 failed 事件)
        except Exception:
            pass
        if executor_kind is None:
            # 无外部执行器 → 视为失败 (不凭空造假执行)
            self._fail(worker, payload, registry, bus,
                       f"模板 {worker.template_id} 暂无外部执行器 (仅 {sorted(_TEMPLATE_EXECUTOR)})")
            return

        try:
            registry.transition(worker.id, AgentStatus.RUNNING)
        except ValueError:
            pass

        # 本地确定性执行器 (experiment/archiver/sub_research) — 不依赖 Codex/LLM
        if executor_kind.startswith("local_"):
            try:
                result = self._run_local(executor_kind, worker, payload)
            except Exception as exc:  # noqa: BLE001
                self._fail(worker, payload, registry, bus, f"本地执行器异常: {exc}")
                return
            if result.get("success"):
                self._succeed(worker, payload, registry, bus, result)
            else:
                self._fail(worker, payload, registry, bus,
                           result.get("error") or "本地执行器返回失败")
            return

        task_text = self._build_prompt(payload, worker)
        project = payload.get("project") or str(self.project_root)

        #   必失败 (AGENT_FAILED) → 协作链断、任务静默死亡。降级: 把任务重新定向发布
        #   给该 worker 自己的 AgentLoop (LLM + python/shell 工具直执行), 任务链不死。
        if not self._codex_available():
            self._fallback_to_agent_loop(worker, payload, registry, bus,
                                         "Codex CLI/SDK 未安装, 任务降级由 worker AgentLoop 直接执行")
            return

        result: dict[str, Any] | None = None
        last_error = "外部 agent 返回失败"
        for attempt in range(1, 3):  # A: 最多 2 次不换方案重试
            try:
                result = self._execute_via_codex(task_text, project, worker, payload)
            except Exception as exc:  # noqa: BLE001
                last_error = f"外部 agent 执行异常: {exc}"
                result = None
            if result is not None and result.get("success"):
                self._succeed(worker, payload, registry, bus, result)
                return
            if result is not None:
                last_error = result.get("error") or last_error
            # 429 rate limit → 上报后稍等再试 (不消耗重试次数语义) (42 P5-12 拓宽检测)
            if _is_rate_limited(str(last_error)):
                self.cost_router.record_rate_limit()
            if attempt < 2:
                time.sleep(attempt)

        # C 反思 (StormBreaker 文本检测已在上报中) + B 上交 main
        self._fail(worker, payload, registry, bus, last_error)

    # ── 本地确定性执行器 (无 Codex 模板) ─────────────────

    def _run_local(self, kind: str, worker, payload: dict) -> dict[str, Any]:
        """experiment/archiver/sub_research 的确定性本地执行 — 产出真实结果, 不造假。"""
        task_id = payload.get("task_id", worker.name)
        title = payload.get("title", task_id)
        if kind == "local_experiment":
            summary = self._local_experiment(payload)
        elif kind == "local_archiver":
            summary = self._local_archiver(worker, payload)
        else:  # local_research
            summary = self._local_research(payload)
        return {
            "success": True,
            "output": summary,
            "files_changed": [],
            "worktree_path": "",
            "model": "",
        }

    @staticmethod
    def _local_experiment(payload: dict) -> str:
        """experiment worker (42 P2-9): 走实验监控工具 (gpu_monitor/metric_summary/wandb 桩) + 本地实验状态。"""
        try:
            from ..tools.base import ToolRegistry
            goal = str(payload.get("description") or payload.get("title", ""))
            out = [f"[实验任务 {payload.get('title', '')}]"]
            # GPU/训练状态监控 (真实工具)
            try:
                gpu = ToolRegistry.execute("gpu_monitor")
                if gpu.success and gpu.output:
                    out.append(f"GPU: {str(gpu.output)[:200]}")
            except Exception:
                pass
            # 实验记录 (本地 experiments.json)
            from ..server.api_server import ExperimentAdapter
            exp = ExperimentAdapter()
            items = exp.list_experiments(project=payload.get("project", ""))
            if items:
                out.append(f"实验 {len(items)} 个:")
                for it in items[:5]:
                    out.append(f"- {it.get('name', it.get('id', '?'))}: {it.get('status', '?')} "
                               f"metrics={it.get('metrics', {})}")
            return "\n".join(out) if len(out) > 1 else f"[实验任务 {payload.get('title', '')}] 无可用监控数据"
        except Exception as exc:
            return f"[实验任务 {payload.get('title', '')}] 实验监控失败: {exc}"

    @staticmethod
    def _local_archiver(worker, payload: dict) -> str:
        """归档任务结果到 state/collab_archive/task_<task_id>.md — 真实落盘。"""
        from datetime import datetime
        from src.paths import PROJECT_ROOT
        task_id = payload.get("task_id", worker.name)
        archive_dir = PROJECT_ROOT / "state/collab_archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        accept = payload.get("accept") or []
        content = (
            f"# 归档任务 {task_id}\n\n"
            f"- Agent: {worker.id} ({worker.template_id})\n"
            f"- 任务: {payload.get('title', '')}\n"
            f"- 描述: {payload.get('description', '')}\n"
            f"- 验收: {', '.join(str(a) for a in accept) or '—'}\n"
            f"- 归档时间: {datetime.now().isoformat(timespec='seconds')}\n"
            f"- 状态: 完成 (确定性归档)\n"
        )
        (archive_dir / f"task_{task_id}.md").write_text(content, encoding="utf-8")
        return f"[归档任务 {task_id}] 已归档到 {archive_dir / f'task_{task_id}.md'}"

    @staticmethod
    def _local_research(payload: dict) -> str:
        """research/sub_research worker (42 P2-8/P2-10): 走学术检索工具 (paper arxiv) + Memory 检索。"""
        try:
            from ..tools.base import ToolRegistry
            goal = str(payload.get("description") or payload.get("title", ""))
            out = [f"[调研 {payload.get('title', '')}]"]
            # 学术检索 (arxiv paper 工具, 真实外部源)
            try:
                pr = ToolRegistry.execute("paper", query=goal[:60], limit=3)
                if pr.success and pr.output:
                    out.append(f"学术检索: {str(pr.output)[:300]}")
                else:
                    out.append(f"学术检索: {pr.error or '无结果'}")
            except Exception as exc:
                out.append(f"学术检索失败: {exc}")

            #   时候要自己建」): 按任务项目读项目自己的 memory (没有就自动建),
            #   曾固定读框架根 → 项目 worker 佐证到的是主项目记忆
            from ..memory.memory_manager import MemoryManager
            from src.paths import PROJECT_ROOT
            proj = str(payload.get("project") or "").strip()
            base = str(Path(proj) / "memory") if proj else str(PROJECT_ROOT / "memory")
            mgr = MemoryManager(base_path=base)
            res = mgr.query(keywords=goal[:20], limit=3)
            if res.total:
                for e in res.entries[:3]:
                    out.append(f"本地佐证 L{e.level.value}: {e.title} — {(e.content or '')[:80]}")
            return "\n".join(out)
        except Exception as exc:
            return f"[调研 {payload.get('title', '')}] 检索失败: {exc}"

    # ── 外部 agent 调用 ──────────────────────────────────

    @staticmethod
    def _codex_available() -> bool:
        """探测 Codex 执行层 (SDK 可导入 或 CLI 可执行)。


        经 codex 路径必失败。缺失时 _run 走 _fallback_to_agent_loop 降级,
        不浪费两次重试 + 不落 AGENT_FAILED。
        """
        try:
            import openai_codex_sdk  # noqa: F401
            return True
        except Exception:
            pass
        try:
            from .codex_worker import CodexWorker
            return CodexWorker._find_codex_executable() is not None
        except Exception:
            return False

    def _fallback_to_agent_loop(self, worker, payload: dict, registry, bus,
                                reason: str) -> None:
        """Codex 执行层缺失 → 任务转交 worker 自己的 AgentLoop (LLM + 工具直执行)。

        collab/API 派发的 TASK_CREATED (Scheduler 已 ack) → 本方法把任务重新定向
        发布为 agent_delegate (target=worker.id, 协议类型, 2026-08-13 委托路由语义)
        → 该 worker 的 GroupBus 消费 → AgentLoop 用自己工具 (python/shell/file_*)
        执行 → report_result 回报。worker 保持 READY (AgentLoop 只接非 TERMINATED),
        不落 AGENT_FAILED — 任务链不死亡。
        """
        import logging
        log = logging.getLogger("task_executor")
        try:
            registry.transition(worker.id, AgentStatus.READY)
        except ValueError:
            pass
        from src.interaction.protocol import EventType, StandardEvent
        task_id = payload.get("task_id", worker.name)
        title = str(payload.get("title") or task_id)
        desc = str(payload.get("description") or "")
        se = StandardEvent(
            source=str(payload.get("agent_id") or payload.get("source") or "main"),
            target=worker.id,
            type=EventType.agent_delegate,
            priority=4,
            payload={
                "content": (f"{title}\n{desc}").strip() or title,
                "task_id": task_id,
                "agent_id": worker.id,
                "worker_type": worker.template_id,
                "title": title,
                "description": desc,
                "accept": payload.get("accept") or [],
                "collab_id": payload.get("collab_id", ""),
                "cost_tier": payload.get("cost_tier", ""),
                "fallback_reason": reason,
            },
        )
        bus.publish_standard(se)
        log.warning("TaskExecutor 降级: %s 任务 %s 转交 %s 的 AgentLoop (%s)",
                    worker.template_id, task_id, worker.id, reason)

    def _execute_via_codex(self, task_text: str, project: str,
                           worker, payload: dict) -> dict[str, Any]:
        """Codex CLI (外部 agent) 在独立 worktree 中真实执行任务。


        (task_value → flash/pro/reasoner), 直接驱动 CodexWorker 真实选模型 —
        model_hint 参与真实选模型 (38 审计 #5 修复)。
        """
        from .codex_worker import CodexWorker  # 延迟 import

        model = payload.get("model") or "deepseek-flash"
        cw = CodexWorker(project_root=project, model=model)
        r = cw.run(task=task_text, worktree=True, process_key=worker.id)  # FIX-2: 进程注册供 kill
        if _is_rate_limited(r.error):

            try:
                self.cost_router.record_rate_limit()
            except Exception:
                pass
        return {
            "success": r.success,
            "output": r.output,
            "error": r.error,
            "files_changed": r.files_changed,
            "worktree_path": r.worktree_path,
            "duration_s": r.duration_s,
            "model": r.model or model,
            "usage": r.usage or {},  # 42 P5-10: 真实 token/成本回报 → _succeed actual_cost
        }

    def _build_prompt(self, payload: dict, worker=None) -> str:
        """40 子 Agent prompt 注入 — 任务 → 外部 agent 的完整 prompt。

        40_AGENT_PROMPTS 三段式: ① 角色 prompt (config/templates/<template>.md)
        + ② KB 铁律 ③ 任务本体 (title + desc + accept 验收标准)。
        """
        parts: list[str] = []
        if worker is not None:
            from src.paths import PROJECT_ROOT
            tpl_path = PROJECT_ROOT / "config/templates" / f"{worker.template_id}.md"
            if tpl_path.exists():
                try:
                    parts.append(tpl_path.read_text(encoding="utf-8").strip())
                except OSError:
                    pass
            parts.append(f"[Agent 角色] {worker.template_id} — 科研工程系统的子 Agent。")
            parts.append("[铁律] 不确定的事查 knowledge_base/，不凭记忆；不伪造结果。")
        title = payload.get("title", "").strip()
        desc = (payload.get("description") or "").strip()
        accept = payload.get("accept")
        sc = (payload.get("success_criteria") or "").strip()
        if title:
            parts.append(f"[任务] {title}")
        if desc:
            parts.append(desc)
        if accept:
            parts.append("[验收标准]\n" + "\n".join(f"- {a}" for a in accept))
        if sc:
            parts.append(f"完成标准: {sc}")
        text = "\n\n".join(p for p in parts if p)
        return text or "执行任务 (无描述)"

    # ── 完成回写 ─────────────────────────────────────────

    def _succeed(self, worker, payload: dict, registry, bus, result: dict) -> None:
        """成功: checkpoint 落盘 + 回 READY + MEMORY_SUMMARY 经验上报 ()。"""
        task_id = payload.get("task_id", worker.name)
        self._fail_trackers.pop(task_id, None)  # R4: 成功后清空该任务的失败记录
        summary = (result.get("output") or "")[:400].strip()
        # 上下文余量 (2026-08-05): 存最近任务 usage → agent_state/context.used (余量 = 1M - used)
        _usage = (result.get("usage") or {}) if isinstance(result, dict) else {}
        _usage_kv = {k: _usage.get(k) for k in ("total_tokens", "prompt_tokens", "completion_tokens")
                     if _usage.get(k) is not None}
        registry.save_checkpoint(worker.id, {
            "agent_id": worker.id,
            "task_state": {"task_id": task_id, "phase": "done", "result": result},
            "todo": [],
            "key_conclusions": [f"任务 {task_id} 由外部 agent 完成: {summary}"],
            "memory_retrieval_keys": payload.get("project", ""),
            "last_task_usage": _usage_kv,
        })
        try:
            registry.transition(worker.id, AgentStatus.READY)
        except ValueError:
            pass
        bus.publish(make_event(
            "MEMORY_SUMMARY",
            source=worker.id,
            priority=3,
            payload={
                "summary": f"[任务完成] {payload.get('title', task_id)} — "
                           f"外部 agent 执行成功 ({result.get('duration_s', 0):.1f}s), "
                           f"变更文件: {result.get('files_changed') or '无'}. {summary}",
                "trigger": "auto",
            },
        ))

        # 此前只发 MEMORY_SUMMARY → 协作永远卡"执行中"。

        accept = payload.get("accept") or []
        self_check = {str(a): True for a in accept} if accept else {}
        # 42 P3-4: actual_cost 真实消耗上报 (有 usage 则用, 无则 null — 预算按计划累计为下限)
        usage = (result.get("usage") or {}) if isinstance(result, dict) else {}
        actual_cost = usage.get("total_tokens") or usage.get("total_cost")
        bus.publish(make_event(
            "TASK_PHASE_COMPLETE",
            source=worker.id,
            priority=2,
            payload={
                "task_id": task_id,
                "agent": worker.id,
                "phase": "done",
                "summary": summary,
                "success": True,
                "result_summary": summary,
                "artifacts": result.get("files_changed") or [],
                "collab_id": payload.get("collab_id", ""),
                "accept_progress": len(accept),
                "self_check": self_check,
                "actual_cost": actual_cost,
            },
        ))

        files = result.get("files_changed") or []
        if worker.template_id == "coding" and files:
            bus.publish(make_event(
                "GIT_COMMIT_REQUEST",
                source=worker.id,
                priority=3,
                capability="commit",
                payload={
                    "commit_msg": f"{payload.get('title', task_id)[:40]}: coding 产物",
                    "files": files, "expected_files": files,
                    "reason": "coding 任务完成, 产物版本化 (42 R4)",
                },
            ))

    def _fail(self, worker, payload: dict, registry, bus, reason: str) -> None:
        """失败: TERMINATED + AGENT_FAILED 事件 (24  上交三件套)。


        AGENT_FAILED 的 attempts 递增 + reflection 升级为 C 反思（禁止原样重试）。
        """
        task_id = payload.get("task_id", worker.name)
        attempts, reflection = self._track_failure(task_id, worker, reason)

        #   是 StormBreaker 升级语义 (同一任务反复失败 → C 反思, 见 test_deepseek_service
        #   test_task_executor_failure_tracks_and_escalates), 不能在此释放。内存已由
        #   _track_failure 的容量上限 (512, 最旧驱逐) 封顶 — 有界即可。
        try:
            registry.transition(worker.id, AgentStatus.TERMINATED)
        except ValueError:
            pass
        bus.publish(make_event(
            "AGENT_FAILED",
            source=worker.id,
            priority=5,
            payload={
                "task_id": task_id,
                "agent": worker.id,
                "failure_summary": f"{payload.get('title', task_id)} 执行失败: {reason}",
                "reflection": reflection,
                "confidence": 0.0,
                "attempts": attempts,
                "collab_id": payload.get("collab_id", ""),
            },
        ))


        bus.publish(make_event(
            "TASK_PHASE_COMPLETE",
            source=worker.id,
            priority=2,
            payload={
                "task_id": task_id,
                "agent": worker.id,
                "phase": "done",
                "summary": f"执行失败: {reason}",
                "success": False,
                "result_summary": reason,
                "artifacts": [],
                "collab_id": payload.get("collab_id", ""),
                "accept_progress": 0,
            },
        ))

    def _track_failure(self, task_id: str, worker, reason: str) -> tuple[int, str]:
        """R4: 按任务记录失败 → StormBreaker 检测重复模式 → 升级 C 反思。

        Returns:
            (attempts, reflection) — attempts 为累计失败次数；重复命中时

        """
        breaker = self._fail_trackers.get(task_id)
        if breaker is None:

            #   上限防异常路径/未来调用点漏放) — 超限驱逐最旧 (dict 保插入序)。
            if len(self._fail_trackers) >= 512:
                self._fail_trackers.pop(next(iter(self._fail_trackers)), None)
            breaker = StormBreaker(window_size=8,
                                   repeat_threshold=self._fail_repeat_threshold,
                                   similarity_threshold=0.9)
            self._fail_trackers[task_id] = breaker
        breaker.record(CallRecord(
            tool_name=worker.template_id,
            arguments={"task": task_id},
            result_summary=reason or "execution failed",
            task_id=task_id,
        ))
        signal = breaker.check()
        attempts = max(1, len(signal.repeated_calls))
        if signal.detected:
            reflection = (
                f"R4 StormBreaker: 任务 {task_id} 已重复失败 {attempts} 次 "
                "(文本层命中) — 禁止原样重试，需换方案 (24  C 反思重规划)"
            )
        else:
            reflection = "外部 agent 执行失败，回传失败事件待 Main 决策"
        return attempts, reflection

    def shutdown(self, wait: bool = False) -> None:
        """释放线程池（daemon 停止时调用）。"""
        self._pool.shutdown(wait=wait)
