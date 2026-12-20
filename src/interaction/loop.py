"""Interaction Layer API Tool-Call Loop 驱动 (01_ARCHITECTURE  /  L4).

循环: 调 API → 解析 tool_calls → executor 执行 → 回传 → 继续, 直到 final response。
   Agent API loop 产出 tool_calls → InteractionExecutor 执行 (权限 + CMD_SAFE)
   → 回传 result → 再调 API → 下一轮 或 final response。

api_engine 接口 (N5 src/agent/api_loop.py 或 DeepSeekService):
  complete(messages: list[ModelMessage], tools=None) -> ModelResponse
    content: 最终文本 (无 tool_calls 时) | tool_calls: [{id, name, arguments}]
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from src.model_adapter.base import ModelMessage

from .executor import COLLAB_TOOL_ROLES, InteractionExecutor

logger = logging.getLogger(__name__)


@dataclass
class LoopResult:
    """一轮完整 tool-call loop 的结果。"""

    final_text: str = ""
    tool_calls: list[dict] = field(default_factory=list)   # 本轮全部 tool_calls
    tool_results: list[dict] = field(default_factory=list)  # 对应结果 (结构化)
    rounds: int = 0
    interrupted: bool = False      # stop_signal 中断 (高优先级输入抢占)
    error: str | None = None       # 未捕获错误 → 供 repair_pipeline (24)
    reasoning_content: str | None = None
    reasoning_time_ms: int = 0


class InteractionLoop:
    """API Tool-Call Loop 驱动 — 原始 API 逐轮 tool_call → 执行 → 回传 → 继续。

    纯引擎 (方案 Z, 2026-08-06): 不持有 frontend、不推任何前端事件。
    流式 delta 与 tool_start 通过 run() 回调暴露，由编排层 (AgentLoop) 决定如何推送
    → 前端事件推送单点收敛 (AgentLoop)，消除 InteractionLoop/AgentLoop 双推 final 的根源。

    Args:
        executor: InteractionExecutor (Tool 执行)
        api_engine: 原始模型调用引擎, complete(messages, tools) -> ModelResponse

            — 真实复杂任务 (下载模型+写脚本+调试 / 编排者轮询等待 worker) 轻松超 20
            轮, 20 轮截停 → 消息 failed "agent 不工作" (DemoArm 实测)。
            60 轮仍封顶防循环 (事件风暴保护, 48 I5), 达上限走收尾轮不吞消息。

    """

    def __init__(self, executor: InteractionExecutor, api_engine: Any,
                 max_rounds: int = 60,
                 stop_signal: threading.Event | None = None):
        self.executor = executor
        self.api_engine = api_engine
        self.max_rounds = max_rounds
        self.stop_signal = stop_signal or threading.Event()

    # ── 主入口 ─────────────────────────────────────────────

    def run(self, messages: list[ModelMessage], caller_agent: Any,
            tools: list[dict] | None = None,
            bootstrap_tools: list[str] | None = None,
            on_delta: Any | None = None,
            on_reasoning: Any | None = None,
            on_tool: Any | None = None,
            on_tool_result: Any | None = None) -> LoopResult:
        """跑 tool-call loop 直到 final response / 中断 / 达到 max_rounds。

        messages 原地追加 tool 往返消息 (调用方持有 = 历史保留)。

        bootstrap_tools (2026-08-14, dsh anchored-standard 移植, 54 §B):
          非 None 时, **首次请求只暴露锚定工具目录** (如 [file_read, shell]),
          一旦 messages 中出现首个 tool 往返 (role="tool" 已 append), 下一轮
          自动恢复完整 tools — 与 dsh tool-bootstrap.mjs 的 session-events 晋升
          逻辑等价 (我们的 session 历史同样含 tool 往返, 老会话首轮即全量)。
          原理 (modeltest 实测): V4 Pro 对 API 可见工具目录强条件化 — 首轮
          窄工具面进入 RL 对齐轨迹, 首调后恢复完整能力。

        D7 流式 (方案 Z): 纯引擎不推任何前端事件，回调暴露给编排层 (AgentLoop):
          on_delta(chunk_text): 提供时透传给 api_engine 的 on_chunk → 流式 delta 推送
            (包括 tool_calls 轮次的思考文本)。

            reasoning-delta) — 透传给 api_engine 的 on_reasoning → 编排层逐 delta 推送
            (曾只在首轮结束取完整 reasoning_content → 前端模拟打字机)。
          on_tool(tool_call): 每个 tool_call 执行前回调 → 编排层推 tool_start 事件。
          on_tool_result(tool_call, tool_result): 每个 tool_call 执行后回调 →

            tool_results, 从不发事件 → 前端只有执行中卡, 永远无完成卡)。


        daemon 转发 preempt → stop_signal.set() → 每轮开头检查红灯 → 停
        代价: 最多等当前 API 调用结束 (几秒)。
        """
        result = LoopResult()
        reasoning_start = time.time()

        def _round_tools() -> list[dict] | None:
            """锚定逻辑: 首轮 (messages 无 tool 往返) 用锚定集, 之后恢复全量。"""
            if not tools:
                return tools
            if not bootstrap_tools:
                return tools
            has_tool_round = any(
                getattr(m, "role", "") == "tool" for m in messages)
            if has_tool_round:
                return tools
            return [t for t in tools if t.get("name") in set(bootstrap_tools)]

        for _round in range(self.max_rounds):
            if self.stop_signal.is_set():
                result.interrupted = True
                break
            try:
                resp = self.api_engine.complete(
                    messages, tools=_round_tools(), on_chunk=on_delta,
                    on_reasoning=on_reasoning)
            except Exception as exc:
                result.error = str(exc)
                logger.exception("api_engine.complete 调用失败 (round %d)", _round)
                break
            result.rounds += 1

            if _round == 0 and resp.reasoning_content:
                result.reasoning_content = resp.reasoning_content
                result.reasoning_time_ms = int((time.time() - reasoning_start) * 1000)

            if resp.tool_calls:
                # 记录 assistant tool_calls 消息 (DeepSeek 要求 tool_calls 后跟 tool 结果, 配对)
                messages.append(ModelMessage(
                    role="assistant", content=resp.content or "",
                    tool_calls=resp.tool_calls, reasoning_content=resp.reasoning_content))

                #   parallel_ok=True 的本地工具 → bounded pool (≤4) 并行;
                #   协作工具 (事件/状态副作用) 与 parallel_ok=False → 串行。
                #   **结果按 model order 提交** (消息顺序 = 调用顺序, 前缀缓存稳定,
                #   harness commitReady L146)。同一轮 tool_calls 全属同一 caller →
                #   executor._caller_agent 多线程写同值无竞态。
                def _is_parallel_ok(name: str) -> bool:
                    if name in COLLAB_TOOL_ROLES:
                        return False
                    try:
                        from src.tools.base import ToolRegistry
                        tool = ToolRegistry.get(name)
                        spec = getattr(tool, "spec", None)
                        if spec is None:
                            return True
                        return bool(getattr(spec, "parallel_ok", True))
                    except Exception:
                        return False
                serial_tcs = [tc for tc in resp.tool_calls
                              if not _is_parallel_ok(str(tc.get("name", "")))]
                para_tcs = [tc for tc in resp.tool_calls
                            if _is_parallel_ok(str(tc.get("name", "")))]
                # tool_start 回调按原顺序 (前端进度卡顺序稳定)
                for tc in resp.tool_calls:
                    if self.stop_signal.is_set():
                        result.interrupted = True
                        return result
                    if on_tool is not None:
                        try:
                            on_tool(tc)
                        except Exception:
                            pass
                executed: dict[str, Any] = {}
                # 串行组: 状态副作用工具 (collab / parallel_ok=False)
                for tc in serial_tcs:
                    executed[tc.get("id")] = self.executor.execute(tc, caller_agent)
                # 并行组: bounded pool, 结果按原顺序收集
                if para_tcs:
                    from concurrent.futures import ThreadPoolExecutor
                    max_workers = min(4, len(para_tcs))
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        fut_map = {
                            i: pool.submit(self.executor.execute, tc, caller_agent)
                            for i, tc in enumerate(para_tcs)}
                        for i, tc in enumerate(para_tcs):
                            executed[tc.get("id")] = fut_map[i].result()
                # 结果按 model order 提交 (消息配对 + 顺序稳定)
                for tc in resp.tool_calls:
                    tool_result = executed.get(tc.get("id"))
                    if tool_result is None:
                        from src.tools.base import ToolResult
                        tool_result = ToolResult.fail("tool_call 未执行 (中断?)")
                    result.tool_calls.append(tc)
                    result.tool_results.append(tool_result.to_dict() if hasattr(tool_result, "to_dict") else {})

                    #   (曾只 append 内部 tool_results, 前端永远等不到完成卡)。
                    if on_tool_result is not None:
                        try:
                            on_tool_result(tc, tool_result)
                        except Exception:
                            pass
                    text = self._tool_result_text(tool_result)
                    messages.append(ModelMessage(
                        role="tool", content=text,
                        tool_call_id=str(tc.get("id", ""))))
                continue

            # 无 tool_calls → final response (delta 已通过 on_delta 实时推送;
            #   final agent_report 由编排层 AgentLoop 统一推送, 保证单点出口)
            result.final_text = resp.content or ""
            return result


        #   → 用户消息标 failed "agent 不工作"):
        #   曾直接标 error → AgentLoop ack_failed → 用户消息 failed + 无任何回复
        #   (明明已干了一大半: 下载/写脚本/轮询 worker 全白费)。
        #   现在: 达到上限 → 再调一次**不带工具**的收尾轮 → LLM 总结当前进展作为
        #   final_text 正常返回 (消息 done + 有回复)。防无限循环语义不变 (仍封顶
        #   max_rounds 轮工具), 只是不再吞消息。收尾轮失败才标 error。
        if not result.final_text and not result.interrupted:
            try:
                resp = self.api_engine.complete(messages, tools=None, on_chunk=on_delta)
                result.final_text = resp.content or ""
                result.rounds += 1
            except Exception as exc:
                logger.exception("max_rounds 收尾轮调用失败")
                result.error = str(exc)
            if not result.final_text:
                result.error = (result.error
                                or f"达到 max_rounds={self.max_rounds} 仍有工具调用")
        return result

    # ── 工具结果 → LLM 文本 ───────────────────────────────

    @staticmethod
    def _tool_result_text(tool_result: Any) -> str:
        """ToolResult → 紧凑文本 (给 LLM 省 token; 结构化输出给机器, 27  双字段)。


        曾 file_tree depth=2 输出 5KB+ 完整喂 LLM → 上下文膨胀 + 后续轮次变慢
        (用户反馈"回应太慢")。截断保头尾 (头给内容, 尾给结束标记)。

        不再硬截断 — 全文写 state_spills/ 外置文件, 上下文留预览+定位符, LLM 可
        file_read 读全文 (曾 4000 字符截断后全文永久不可读)。
        """
        _TOOL_TEXT_MAX = 4000
        if tool_result is None:
            return "ERROR: 工具无返回"
        if not getattr(tool_result, "success", False):
            return f"ERROR: {getattr(tool_result, 'error', '') or '工具执行失败'}"
        out = getattr(tool_result, "output", None)
        if isinstance(out, dict):
            try:
                text = json.dumps(out, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(out)
        else:
            text = str(out or "")
        if len(text) > _TOOL_TEXT_MAX:
            # P1: 超 16KB → 外置全文 + 预览定位符 (LLM 可 file_read 补读全文)
            from src.tools.spill import MAX_INLINE_BYTES, maybe_spill
            if len(text.encode("utf-8", errors="replace")) > MAX_INLINE_BYTES:
                return maybe_spill(text)
            head = text[:_TOOL_TEXT_MAX - 60]
            tail = text[-40:] if len(text) > 4000 else ""
            text = f"{head}\n...[输出截断, 原长 {len(text)} 字符, 保留头部]...\n{tail}"
        return text
