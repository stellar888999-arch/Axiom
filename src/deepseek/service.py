"""
DeepSeek Model Service — 认知层 LLM 调用统一出口 (38 审计 A5+A2 接线)

把 DeepSeekAdapter 从"只被测试引用"接进生产流，并在 Model Adapter 输出端

  R1 Scavenger  — tool_calls 为空但 reasoning 有工具意图 → 捞回
  R3 Truncation — finish_reason=length / arguments 截断 JSON → 修复

生产消费者（让 Adapter + R1/R3 从死代码变成可达代码）:
  - ReviewPanel 评审小组 reasoner (23, DeepSeek 钩子预留 → 接通, 见 daemon 接线)
  - Radar deep_read (32) / Transfer generate_hypothesis (33) 复用同一出口

无 DEEPSEEK_API_KEY 时 available()=False → 调用方回退确定性方案（评审默认 reasoner）。
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Callable

from src.model_adapter.base import ModelMessage, ModelResponse
from src.model_adapter.responses import PRO_MODEL, PRO_PROVIDER, ResponsesAdapter
from src.repair.scavenger import Scavenger



#   全局共享 (跨所有 service 实例/线程) — 同 provider 同时进行的 API 调用数被 cap,
#   从源头不超限 → 减少 429 → 不用失败重试 (free 模型限流低, 如 opencode_zen/go)。

#   并发请求排队等槽位, 无论 zen 实际限流是几都绝不超); deepseek 付费并发高 (500/1500) → 大 cap。
_PROVIDER_SEM_CAPS: dict[str, int] = {
    "opencode_zen": 1,
    "opencode_go": 1,
}
_PROVIDER_SEMS: dict[str, threading.Semaphore] = {}
_PROVIDER_SEMS_LOCK = threading.Lock()


def _provider_sem(provider_id: str | None) -> threading.Semaphore:
    """按 provider 取全局并发信号量 (惰性建, cap 可调 _PROVIDER_SEM_CAPS)。"""
    key = provider_id or "deepseek"
    cap = _PROVIDER_SEM_CAPS.get(key, 20)
    with _PROVIDER_SEMS_LOCK:
        sem = _PROVIDER_SEMS.get(key)
        if sem is None:
            sem = threading.Semaphore(cap)
            _PROVIDER_SEMS[key] = sem
        return sem
from src.repair.truncation import TruncationFixer

logger = logging.getLogger(__name__)

Reviewer = Callable[[str, dict, list[dict], int, list[dict] | None], dict]


class DeepSeekService:
    """DeepSeek 认知层服务 — chat + Repair 热路径统一封装。

    adapter 懒加载（避免无 key 时 import 即炸）；无 key 时 available()=False，
    调用方回退确定性方案。
    """

    def __init__(self, adapter=None, model: str = "deepseek-flash",
                 provider_id: str | None = None):
        self._adapter = adapter
        self._adapter_injected = adapter is not None
        self._model = model

        self._provider_id = provider_id
        self._cache_shape = None  # 上次 prefix 快照 (CacheShape 接线, 38 A5)

    @property
    def adapter(self):
        if self._adapter is None:
            from .api_adapter import create_deepseek_adapter
            self._adapter = create_deepseek_adapter(model=self._model,
                                                    provider_id=self._provider_id)
        return self._adapter

    def _use_responses(self, model: str | None) -> bool:
        return not self._adapter_injected and (
            self._provider_id == PRO_PROVIDER or (model or self._model) == PRO_MODEL
        )

    @staticmethod
    def available() -> bool:
        """是否可用 — provider store 有激活 provider 的 key, 或 env 有 DEEPSEEK_API_KEY。"""
        from src.env_loader import load_env
        import os
        load_env()
        if os.environ.get("DEEPSEEK_API_KEY"):
            return True

        try:
            from src.server.provider_store import ProviderStore
            prov = ProviderStore().active()
            return bool(prov and prov.get("api_key"))
        except Exception:
            return False

    def complete(self, messages: list[ModelMessage], tools=None,
                 temperature: float = 0.7, max_tokens: int = 4096,
                 model: str | None = None,
                 on_chunk: callable = None,
                 on_reasoning: callable = None) -> ModelResponse:
        """chat + Repair 热路径后处理（R1 Scavenger + R3 Truncation）。


        on_chunk(text): 提供时使用流式 API，每收到 text delta 回调（D7 SSE delta — 一次 API 调用同时完成推理+推送）。

          与 on_chunk 同生命周期，每收到 reasoning_content delta 回调（曾只累积
          到最终 ModelResponse.reasoning_content, 前端拿到完整文本后模拟打字机）。
        """
        self._monitor_cache_shape(messages, tools)
        kwargs: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        if model:
            kwargs["model"] = model


        #   异步自动汇报线程也走 complete → 同样受控, 与主会话调用协调。
        use_responses = self._use_responses(model)
        sem = _provider_sem(PRO_PROVIDER if use_responses else self._provider_id)
        with sem:
            if use_responses:
                resp = ResponsesAdapter().chat(
                    messages, tools=tools, **kwargs,
                    on_chunk=on_chunk, on_reasoning=on_reasoning,
                )
            elif on_chunk is not None:
                # D7: 流式路径 — 边收边推 delta，同时累积完整 ModelResponse（一次 API 调用）
                resp = self._complete_with_stream(messages, tools, on_chunk,
                                                  on_reasoning=on_reasoning, **kwargs)
            else:
                # 非流式路径（评审等无前端场景）
                resp = self.adapter.chat(messages, tools=tools, **kwargs)
        # P1 (2026-08-14, harness token-meter 移植): usage 四桶统计 — 量化前缀缓存
        # 命中率 (P0-1/P0-2 收益可观测), 失败静默。
        try:
            from .usage_stats import record
            record(resp.usage)
        except Exception:
            pass
        return apply_repair(resp)

    def _complete_with_stream(self, messages: list[ModelMessage], tools,
                              on_chunk: callable,
                              on_reasoning: callable | None = None,
                              **kwargs) -> ModelResponse:
        """流式调用 + 累积 tool_calls + per-chunk 回调 → 返回完整 ModelResponse。

        从 SSE 流中增量重建: content 文本 + tool_calls（按 index 累积）+ usage。
        on_chunk 在每个 text delta 到达时立即回调（不等流结束）。
        on_reasoning (2026-08-16): 每个 reasoning_content delta 到达时立即回调
          （工作区对话思维链真流式; 曾只累积, 前端模拟打字机）。
        """
        full_text = ""
        reasoning_text = ""
        tool_call_acc: dict[int, dict] = {}  # index → {id, name, arguments}
        usage = None
        model_name = self._model
        finish_reason = "stop"

        for chunk in self.adapter.chat_stream(messages, tools=tools, **kwargs):
            choices = chunk.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    full_text += content
                    on_chunk(content)
                # P3-11 (2026-08-06): 流式路径曾不累积 reasoning_content → ModelResponse
                #   恒 None → R1 Scavenger (apply_repair 检查 reasoning_content 找遗忘
                #   tool_call) 在流式路径永不触发, 只有非流式能捞回。
                rc = delta.get("reasoning_content", "")
                if rc:
                    reasoning_text += rc

                    if on_reasoning is not None:
                        try:
                            on_reasoning(rc)
                        except Exception:
                            pass

                # 累积 tool_calls (流式分片到达，按 index 合并)
                tc_delta = delta.get("tool_calls")
                if tc_delta:
                    for tc in tc_delta:
                        idx = tc.get("index", 0)
                        if idx not in tool_call_acc:
                            tool_call_acc[idx] = {"id": "", "name": "", "arguments": ""}
                        if "id" in tc and tc["id"]:
                            tool_call_acc[idx]["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if "name" in fn:
                            tool_call_acc[idx]["name"] = fn["name"]
                        if "arguments" in fn:
                            tool_call_acc[idx]["arguments"] += fn["arguments"]

                if chunk.get("finish_reason"):
                    finish_reason = chunk.get("finish_reason", "stop")

            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("model"):
                model_name = chunk["model"]

        # 归一化 tool_calls: 排序 + 解析 arguments JSON 字符串
        tool_calls = None
        if tool_call_acc:
            tool_calls = []
            for i in sorted(tool_call_acc.keys()):
                tc = tool_call_acc[i]
                args = tc.get("arguments", "")
                try:
                    parsed = json.loads(args) if args else {}
                except json.JSONDecodeError:
                    parsed = {}
                tool_calls.append({
                    "id": tc["id"],
                    "type": "function",
                    "name": tc["name"],
                    "arguments": parsed,
                })

        resp = ModelResponse(
            content=full_text,
            tool_calls=tool_calls,
            usage=usage,
            model=model_name,
            finish_reason=finish_reason,
            reasoning_content=reasoning_text or None,
        )
        return apply_repair(resp)

    def complete_stream(self, messages: list[ModelMessage], tools=None,
                        on_chunk: callable = None,
                        on_reasoning: callable = None,
                        temperature: float = 0.7, max_tokens: int = 4096,
                        model: str | None = None) -> str:
        """D7: 流式调用 + per-chunk 回调 → 返回累积全文。

        on_chunk(text: str): 每次收到 text delta 时调用 (供 InteractionLoop 推送 delta 事件)。

          (普通对话/Sub-Chat 思维链显示; 曾丢弃 reasoning 只发 content → 前端看不到思考)。
        返回: 完整累积文本。
        """
        if self._use_responses(model):
            return self.complete(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens,
                model=model, on_chunk=on_chunk, on_reasoning=on_reasoning,
            ).content
        self._monitor_cache_shape(messages, tools)
        kwargs: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        if model:
            kwargs["model"] = model

        sem = _provider_sem(self._provider_id)
        with sem:
            full = ""
            for chunk in self.adapter.chat_stream(messages, tools=tools, **kwargs):
                choices = chunk.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        full += content
                        if on_chunk:
                            on_chunk(content)
                    reasoning = delta.get("reasoning_content", "")
                    if reasoning and on_reasoning:
                        on_reasoning(reasoning)
            return full

    def _monitor_cache_shape(self, messages: list[ModelMessage], tools) -> None:
        """CacheShape 接线 (38 A5): 每次调用拍 prefix 快照，形状变化 → cache miss 告警。

        对应 26 铁律: System Prompt + Tool Schema 写入后不可变。
        监控层 — 失败/缺 tools 不阻塞调用。
        """
        try:
            from .cache_shape import CacheShapeManager

            #   → Agent 目录 (第 2 条 system) 的波动永不告警 — KB 记录"监控没抓到"
            #   是结构性的。现拼接全部 system 消息参与形状哈希, 目录/压缩摘要等
            #   前缀变化真正可观测。
            system_parts = [m.content for m in messages
                            if m.role == "system" and isinstance(m.content, str)]
            system_prompt = "\n".join(system_parts) if system_parts else ""

            #   无 system → shape 与主会话完全不同 → 每次汇报误报 "cache miss 违反 26 铁律"。
            #   辅助调用不参与主会话前缀缓存, 跳过对比 (保留主会话上次 shape, 不污染)。
            if not system_prompt:
                return
            tool_dicts = []
            for t in tools or []:
                if hasattr(t, "__dict__"):
                    tool_dicts.append({
                        "name": getattr(t, "name", ""),
                        "description": getattr(t, "description", ""),
                        "parameters": getattr(t, "parameters", {}),
                    })
                elif isinstance(t, dict):
                    tool_dicts.append(t)
            shape = CacheShapeManager.capture(system_prompt=system_prompt, tools=tool_dicts)
            if self._cache_shape is not None and shape.prefix_hash != self._cache_shape.prefix_hash:
                logger.warning(
                    "CacheShape: prefix 形状变化 → 本轮 cache miss "
                    "(system/tools 被修改, 违反 26 铁律 — 成本上升)")
            self._cache_shape = shape
        except Exception:
            pass

    # ── ReviewPanel 评审 reasoner (23) ─────────────────────

    def make_reasoner(self, fallback: Reviewer,
                      model: str | None = None) -> Reviewer:
        """构造 DeepSeek 版评审 reasoner — 服务不可用/调用失败时回退确定性方案。



        None = 服务默认模型）。
        """
        svc = self

        def reasoner(agent_id: str, entry: dict, kb: list[dict],
                     round_no: int, others: list[dict] | None = None,
                     call_model: str | None = None) -> dict:
            # P2 MF2 (2026-08-06): 曾 reasoner 无 model 参数 → review._call_reasoner
            #   按评审员 model_hint 传 model= 恒 TypeError → 回退 → MF2 档位从未生效。
            #   现运行期可覆盖 (call_model 优先于构造 model)。
            if not svc.available():
                return fallback(agent_id, entry, kb, round_no, others)
            try:
                # 42 P5-7 (2026-08-04): 每个评审员读不同的 KB 子采样 — 曾全员读同一
                #   kb[:8] 前 8 条 → 对新内容全员同一结论 + 空引用, 评审"机械一致",

                sample_kb = _sample_kb(kb, agent_id)
                prompt = _build_review_prompt(entry, sample_kb, round_no, others)
                resp = svc.complete(
                    [ModelMessage(role="user", content=prompt)],
                    temperature=0.3, max_tokens=1200, model=call_model or model,
                )
                return _parse_review(resp.content)
            except Exception as exc:
                logger.warning("DeepSeek reasoner 调用失败, 回退确定性: %s", exc)
                return fallback(agent_id, entry, kb, round_no, others)

        return reasoner


# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════

def apply_repair(resp: ModelResponse) -> ModelResponse:
    """在 Model Adapter 输出端挂 R1/R3 — 零额外 LLM 成本（纯格式层）。"""
    # R1 Scavenger: 想了但没输出 → 从 reasoning 捞回 tool_call
    if not resp.tool_calls and Scavenger.has_forgotten_calls(
            resp.tool_calls, resp.reasoning_content, resp.content):
        calls = Scavenger.extract_and_convert(resp.reasoning_content or "",
                                              resp.content or "")
        if calls:
            resp.tool_calls = calls
            logger.info("R1 Scavenger: 从 reasoning 捞回 %d 个 tool_call", len(calls))

    # R3 Truncation: 单个 tool_call 的 arguments 截断修复
    if resp.tool_calls:
        resp.tool_calls = [_repair_tool_call_args(tc) for tc in resp.tool_calls]

    # R3: content 是截断 JSON → 修复（finish_reason=length 硬信号）
    if resp.finish_reason == "length" and resp.content:
        fixed = _repair_content_truncation(resp.content)
        if fixed is not None:
            resp.content = fixed
            logger.info("R3 Truncation: 修复 content 截断 JSON")

    return resp


def _repair_tool_call_args(tc: dict) -> dict:
    """修复单个 tool_call 的截断 arguments（R3）——API 返回的 arguments 是 JSON 字符串。"""
    args_raw = tc.get("arguments")
    if isinstance(args_raw, dict):
        return tc  # 已是对象
    text = args_raw if isinstance(args_raw, str) else ""
    if not text or not text.strip():
        return tc
    try:
        json.loads(text)
        return tc  # 完整 JSON
    except json.JSONDecodeError:
        pass
    result = TruncationFixer.detect(text, finish_reason="length")
    if result.is_truncated and result.fixed_args is not None:
        tc["arguments"] = result.fixed_args
        logger.info("R3 Truncation: 修复 %s 的截断 arguments", tc.get("name"))
    elif result.is_truncated and result.fixed_json:
        tc["arguments"] = result.fixed_json
    return tc


def _repair_content_truncation(content: str) -> str | None:
    """content 是截断的 tool_call JSON → 尝试修复，成功返回修复后的完整 content。"""
    json_str = TruncationFixer.extract_tool_call_json(content)
    if not json_str:
        return None
    result = TruncationFixer.detect(json_str, finish_reason="length")
    if result.is_truncated and result.fixed_json:
        return content.replace(json_str, result.fixed_json)
    return None


# ═══════════════════════════════════════════════════════════════
# 评审 prompt 构建 / 结论解析 (23)
# ═══════════════════════════════════════════════════════════════

def _sample_kb(kb: list[dict], agent_id: str, size: int = 5) -> list[dict]:
    """按评审员 id 分散采样共享 KB — 42 P5-7: 不同评审员读不同 KB 子集。

    agent_id 稳定散列 → 起始偏移 → 循环取 size 条。KB ≤ size 时全员读全量

    """
    if not kb:
        return []
    n = len(kb)
    if n <= size:
        return kb
    import hashlib
    start = int(hashlib.md5(agent_id.encode("utf-8")).hexdigest(), 16) % n
    return [kb[(start + i) % n] for i in range(size)]


def _build_review_prompt(entry: dict, kb: list[dict], round_no: int,
                         others: list[dict] | None) -> str:
    """构造评审 prompt — 待评条目 + 共享 KB 节选 + 他人结论（Round3）。
    S1 (2026-08-05): 精简 — KB 节选 8→5 条 / 内容 200→150 chars / 条目 1500→1000
    （一次评审 9 次 LLM, 每次省 ~1k token, 一次省 ~9k）。"""
    sample = kb[:5] if kb else []
    kb_block = "\n".join(
        f"- [{k.get('id', '?')}] {k.get('title', '')}: {str(k.get('content', ''))[:150]}"
        for k in sample
    ) or "(无 KB)"
    entry_block = json.dumps(entry, ensure_ascii=False, default=str)[:1000]
    others_block = ""
    if others:
        others_block = "\n其他评审结论（Round3 可参考, 但必须基于 KB）:\n" + "\n".join(
            f"- {o.get('agent', '?')}: {o.get('conclusion', '')} 引用 {o.get('citation', '')}"
            for o in others
        )
    return (
        "你是知识评审员。判断一条经验是否值得入库（高价值且可验证）。优先引用共享 KB 佐证；"
        "若共享 KB 与本条目主题无关（找不到相关证据），基于条目自身的质量与逻辑判断，"
        "citation 留空并在 note 注明'无相关 KB'（这不是否决理由, 只是无法引用）。\n"
        f"轮次: Round {round_no}\n"
        f"待评审条目:\n{entry_block}\n\n"
        f"共享 KB（节选）:\n{kb_block}\n"
        f"{others_block}\n"
        '只输出一行 JSON: {"conclusion": "pass"|"reject", "citation": "kb_id或空", "note": "一句话理由"}'
    )


def _parse_review(content: str) -> dict:
    """从模型输出解析评审结论 — 优先 JSON，退化关键词判断。"""
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            data = json.loads(text[start:end + 1])
            conclusion = "pass" if str(data.get("conclusion", "")).strip().lower() == "pass" else "reject"
            return {
                "conclusion": conclusion,
                "citation": str(data.get("citation", "") or ""),
                "note": str(data.get("note", "") or ""),
            }
        except json.JSONDecodeError:
            pass
    low = text.lower()
    conclusion = "pass" if ("pass" in low and "reject" not in low) else "reject"
    return {"conclusion": conclusion, "citation": "", "note": text[:200]}
