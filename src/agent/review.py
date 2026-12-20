"""


对应 23_MULTI_AGENT_DECISION.md:







  - 评审员选择 = 空闲管理层优先（planner/mem_mgr/research），排除本任务 manager + experiment；
    <3 补临时（Temporary Pool 用完即杀），≥3 全上。
  - 允许不同级模型（Pro/Flash 混搭）— 推翻"评审必须同级"；前提是评审员能完全读取
    相关文档/KB（事实基础一致）。每个评审员按自己的 model_hint 档位调用 reasoner。

reasoner 接口 (可插拔, 默认确定性 KB 佐证，DeepSeek 钩子预留):
    reasoner(agent_id, entry, kb, round_no, others, model=None) -> {"conclusion", "citation", "note"}
      conclusion: "pass" | "reject"


"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from .models import AgentPool, AgentStatus
from .registry import AgentRegistry
from ..events.sqlite_bus import IEventBus
from ..events.types import Event, make_event

Reviewer = Callable[..., dict]  # (agent_id, entry, kb, round_no, others=None, model=None)


def build_reasoner(service=None) -> Reviewer:
    """构建评审 reasoner — DeepSeek 可用时用 LLM 版，否则确定性。

    生产接线 (38 审计 A5): 让 DeepSeek Adapter + Repair 从"只被测试引用"
    变成评审小组的真实 reasoner。无 key / 调用失败自动回退 default_reasoner。
    """
    try:
        from ..deepseek.service import DeepSeekService
        svc = service or DeepSeekService()
        if svc.available():
            return svc.make_reasoner(default_reasoner)
    except Exception:
        pass
    return default_reasoner


def _tokenize(text: str) -> set[str]:
    """英文词 + 中文双字组（与 MemoryIndex 同风格的关键词提取）。"""
    tokens: set[str] = set()
    for m in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower()):
        if m not in {"the", "and", "for", "with", "this", "that"}:
            tokens.add(m)
    chars = re.findall(r"[一-鿿]", text)
    for i in range(len(chars) - 1):
        tokens.add(chars[i] + chars[i + 1])
    return tokens


def default_reasoner(agent_id: str, entry: dict, kb: list[dict],
                     round_no: int, others: list[dict] | None = None,
                     model: str | None = None) -> dict:
    """默认确定性 reasoner — 共享 KB 佐证（23  强制引用）。

    每个 reviewer 用不同 KB 采样（seed 由 agent_id 派生），样本有差异才能产生
    真实的多数决动力学（不同 reviewer 读到不同证据 → 可能分歧 → Round3 修正）。
    Round3 时若看到他人有引用而自己的样本没读到 → 采纳证据修正结论。

    """
    content = str(entry.get("content", ""))
    target = _tokenize(content)

    # KB 采样: 3 个 reviewer 各看 kb[seed::3] 子集（互不相同但都来自同一共享 KB）
    # 42 P5-4 (2026-08-04): seed 用 agent_id 的稳定散列而非末尾序号 %3 —
    #   曾 planner_1/memory-manager_1/research_1 全是 id%3==1 → 读同一 KB 子集,
    #   3 票重复, 评审独立性被破坏。
    try:
        import hashlib
        seed = int(hashlib.md5(agent_id.encode("utf-8")).hexdigest(), 16) % 3
    except (ValueError, IndexError, TypeError):
        seed = 0
    sample = kb[seed::3] if len(kb) >= 3 else kb

    best: tuple[int, dict] | None = None  # (shared_keywords, entry)
    for k in sample:
        kb_text = f"{k.get('title', '')} {k.get('content', '')}"
        shared = len(target & _tokenize(kb_text))
        if shared >= 2 and (best is None or shared > best[0]):
            best = (shared, k)


    if round_no >= 3 and best is None and others:
        for o in others:
            if o.get("citation"):
                best = (1, {"id": o["citation"], "title": o.get("note", "他人引用")})
                break

    if best is not None:
        k = best[1]
        return {
            "conclusion": "pass",
            "citation": k.get("id", "kb"),
            "note": f"KB 佐证: {k.get('title', '')[:20]} 与条目共享 {best[0]} 个关键词",
        }

    #   确定性 reasoner 无"质量判断"能力 — KB 不匹配时不能自动 pass 或 reject,
    #   交 _judge 的 undecided→Main 路径仲裁 (比永远 reject/pass 都更可靠)。
    return {"conclusion": "reject", "citation": "",
            "note": "无共享 KB 证据 — 确定性无法判断质量, 交 Main 仲裁 (P5-24)"}


def load_kb_from_path(path: str | Path) -> list[dict]:
    """默认 KB 加载器 — 扫描 memory 目录下的全部 JSON 条目（共享 KB）。"""
    base = Path(path)
    entries: list[dict] = []
    if not base.exists():
        return entries
    for f in base.rglob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("content"):
                data.setdefault("id", f.stem)
                entries.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    return entries


class ReviewPanel:
    """多数决评审小组 — REVIEW_REQUEST 消费者 (23  编排链路)。"""

    def __init__(
        self,
        registry: AgentRegistry,
        bus: IEventBus,
        reasoner: Reviewer | None = None,
        kb_loader: Callable[[Event], list[dict]] | None = None,
        num_reviewers: int = 3,
        max_rounds: int = 3,
        reviewer_template: str = "reviewer",
        consumer_id: str = "scheduler",
    ):
        self.registry = registry
        self.bus = bus
        self.reasoner = reasoner or default_reasoner
        self.kb_loader = kb_loader
        self.num_reviewers = num_reviewers
        self.max_rounds = max_rounds
        self.reviewer_template = reviewer_template
        self.consumer_id = consumer_id


    _MANAGEMENT_TEMPLATES = ("planner", "memory_manager", "research")

    # ── 消费入口 ─────────────────────────────────────────

    def drain(self, limit: int = 10) -> int:
        """消费一批 REVIEW_REQUEST（低优先级, 空闲时消费 23 ）→ 逐条跑评审。"""
        events = self.bus.consume(self.consumer_id,
                                  capabilities={"scheduler", "review"},
                                  event_types={"REVIEW_REQUEST", "REVIEW_RESULT"}, limit=limit)
        handled = 0
        for evt in events:
            if evt.type != "REVIEW_REQUEST":
                continue
            try:
                self.run_panel(evt)
                self.bus.ack(self.consumer_id, evt.id)
                handled += 1
            except Exception:
                self.bus.ack(self.consumer_id, evt.id, failed=True)
        return handled



    def run_panel(self, request: Event) -> Event:
        """对一个 REVIEW_REQUEST 跑完整评审，返回发布的 REVIEW_RESULT。"""

        kb = self.kb_loader(request) if self.kb_loader else []
        entry = request.payload.get("entry", {})


        reviewers = self._select_reviewers(request)

        # Round 1: 独立推理（各自结论 + KB 引用）
        round1 = [
            self._reason(rv, entry, kb, round_no=1) for rv in reviewers
        ]
        # Round 2: 互相质疑（指出矛盾，必须基于 KB）
        round2 = [
            self._critique(rv, entry, kb, round1, i) for i, rv in enumerate(reviewers)
        ]

        round3 = [
            self._revise(rv, entry, kb, round1, round2, i)
            for i, rv in enumerate(reviewers)
        ]

        result = self._judge(request, reviewers, round3)
        published = self._publish_result(request, result)


        self.registry.cleanup_temporary()
        return published



    def _select_reviewers(self, request: Event) -> list:
        """选择评审员 — 空闲管理层优先，<num 补临时，封顶 num_reviewers，允许不同级模型。


          - 候选 = READY 状态且模板属于 planner/memory_manager/research 的 agent
          - 排除: 请求方 request.source + experiment + RUNNING(忙碌)
                 + 本协作已执行任务的 worker (exclude_agents, 不评自己干的活)
          - 封顶 num_reviewers: 候选超量按 id 稳定取前 num 个 —
            (曾 "≥3 全上" → registry 堆积 READY 历史 worker 凑 5 人评审, 超契约 + 冗余票)
          - < num_reviewers → 补 Temporary Pool 评审员（用完即杀）
        每个评审员保留自己的 model_hint（Pro/Flash 混搭 — 事实基础一致即可）。
        """
        exclude = {request.source, "experiment"}
        exclude.update(request.payload.get("exclude_agents") or [])
        busy = {a.id for a in self.registry.list_agents()
                if a.status == AgentStatus.RUNNING}
        candidates = [
            a for a in self.registry.list_agents()
            if a.status == AgentStatus.READY
            and a.template_id in self._MANAGEMENT_TEMPLATES
            and a.id not in exclude and a.id not in busy
        ]
        # 42 P5-4: 封顶 num_reviewers — 稳定序(按 id)取前 num 个, 不无限上人
        selected = sorted(candidates, key=lambda a: a.id)[:self.num_reviewers]

        for i in range(max(0, self.num_reviewers - len(selected))):
            temp = self.registry.spawn_temporary(
                self.reviewer_template, f"reviewer_{i}", manager_id="main")
            self.registry.transition(temp.id, AgentStatus.READY)
            selected.append(temp)
        return selected

    # ── 三轮步骤 ─────────────────────────────────────────

    def _call_reasoner(self, reviewer, entry: dict, kb: list[dict],
                       round_no: int, others: list[dict] | None = None) -> dict:
        """按评审员模型档位调用 reasoner（MF2 允许不同级）。

        reviewer.model_hint → reasoner(model=...)；确定性 reasoner 忽略 model，
        自定义 reasoner 不支持 model 参数时回退无 model 调用。
        """
        try:
            return self.reasoner(reviewer.id, entry, kb, round_no, others,
                                 model=getattr(reviewer, "model_hint", None))
        except TypeError:
            return self.reasoner(reviewer.id, entry, kb, round_no, others)

    def _reason(self, reviewer, entry: dict, kb: list[dict], round_no: int) -> dict:
        """Round 1: 独立推理。"""
        out = self._call_reasoner(reviewer, entry, kb, round_no)
        return {"agent": reviewer.id, "conclusion": out.get("conclusion", "reject"),
                "citation": out.get("citation", ""), "note": out.get("note", "")}

    def _critique(self, reviewer, entry: dict, kb: list[dict],
                  round1: list[dict], index: int) -> dict:
        """Round 2: 互相质疑。质疑必须基于 KB 证据（23  Round2），不能"我觉得"。"""
        mine = round1[index]
        others = [r for i, r in enumerate(round1) if i != index]
        critique: list[str] = []
        for o in others:
            if o["conclusion"] != mine["conclusion"]:
                if not o["citation"]:
                    critique.append(f"{o['agent']} 结论无 KB 引用 (weight=0)")
                else:
                    critique.append(f"{o['agent']} 引用 {o['citation']} 与我的判断冲突")
        return {"agent": reviewer.id, "critique": critique or ["无异议"]}

    def _revise(self, reviewer, entry: dict, kb: list[dict],
                round1: list[dict], round2: list[dict], index: int) -> dict:
        """Round 3: 基于质疑修正（最多 3 轮, Round 3 后强制出结论）。"""
        r1 = round1[index]
        others_r1 = [r for i, r in enumerate(round1) if i != index]
        out = self._call_reasoner(reviewer, entry, kb, round_no=3, others=others_r1)
        return {"agent": reviewer.id, "conclusion": out.get("conclusion", r1["conclusion"]),
                "citation": out.get("citation", r1["citation"]), "note": out.get("note", r1["note"])}

    def _judge(self, request: Event, reviewers: list, round3: list[dict]) -> dict:
        """判定 (23  +  强制引用 + P5-24 2026-08-05 修复)。

        42 P5-3 (2026-08-04): 曾只数 conclusion 不看 citation — 5 票 kb_citation 全空


        README 安装"），LLM 合法返回空引用 → 全票被丢弃 → n_pass=n_reject=0 → **永远 reject**。
        修复:

            (找不到支持证据本身是合法否决理由 — 曾把 reject 也丢弃);
          - 全票无引用 (KB 与主题完全无关): 退化为普通多数决 — 评审员的真实结论生效,
            不再因无法引用而永远 reject。
        """
        n_pass_all = sum(1 for r in round3 if r["conclusion"] == "pass")
        n_reject_all = sum(1 for r in round3 if r["conclusion"] == "reject")
        has_any_cite = any(r.get("citation") for r in round3)
        if has_any_cite:
            n_pass = sum(1 for r in round3 if r["conclusion"] == "pass" and r.get("citation"))
            n_reject = n_reject_all
        else:
            n_pass, n_reject = n_pass_all, n_reject_all
        if n_pass >= 2:
            verdict, undecided = "pass", False
        elif n_reject >= 2:

            #   → 评审员无证据判断真伪 → undecided 交 Main 仲裁, 不自动拒绝。
            #   曾全票 reject 直接 reject (KB 无关时"永远 reject"—— c_006/007 实测复现)
            if not has_any_cite:
                verdict, undecided = "reject", True
            else:
                verdict, undecided = "reject", False
        else:
            verdict, undecided = "reject", True  # 1:1:1 / 引文不足 → 不写未验证知识，交给 Main
        minority = self._find_minority(round3, verdict)
        return {
            "verdict": verdict,
            "undecided": undecided,
            "votes": {r["agent"]: {"conclusion": r["conclusion"],
                                   "kb_citation": r["citation"]} for r in round3},
            "minority": minority,
        }

    @staticmethod
    def _find_minority(round3: list[dict], verdict: str) -> str:
        minority = [r["agent"] for r in round3 if r["conclusion"] != verdict]
        return "; ".join(minority) if minority else ""

    def _publish_result(self, request: Event, result: dict) -> Event:
        """发布 REVIEW_RESULT (29 ): {request_id, verdict, votes, minority}。"""
        payload: dict[str, Any] = {
            "request_id": request.id,
            "verdict": result["verdict"],
            "votes": result["votes"],
            "minority": result["minority"],
        }
        if result["undecided"]:
            payload["undecided"] = True
            payload["defer_to_main"] = True
        return self.bus.publish(make_event(
            "REVIEW_RESULT",
            source=self.consumer_id,
            priority=3,
            target=request.source if request.source != self.consumer_id else None,
            payload=payload,
        ))
