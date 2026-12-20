"""



  写锁: 所有 Agent 不直接写 Memory，只向事件总线 push MEMORY_SUMMARY 事件，

  质量门: 分类、评级、去重、冲突处理全归 Manager。


  **workflow 轨迹 + agent 简短 summary** —

  - 只上报简短总结 (summary, 一句话/几句) + 本次执行轨迹的 bus seq 区间
  - Manager 从 bus 拉取轨迹 (tool_start/tool_result/委派/汇报) **自动生成 context**
  - 分类/评级基于 summary + 轨迹特征 (确定性启发式), 提炼权完全归 Manager
  - 触发: trigger="auto" (任务结束 loop 自动发) | "manual" (agent 主动上报)


  收到 MEMORY_SUMMARY
    ├─ 1. 解析 & 校验      → 缺 summary 丢弃
    ├─ 1.5 拉工作流轨迹    → [workflow_from_seq, workflow_to_seq] 区间该 agent 的执行轨迹
    ├─ 2. 分类 (classify)  → summary + 轨迹特征 → MemoryType（默认 experience）
    ├─ 3. 评级 (rate)      → trigger 基准 + 因果闭环 + 轨迹成败特征
    ├─ 4. 去重 (dedupe)    → 与已有条目语义相似度 > 0.9 → 判定重复
    ├─ 5. 冲突检测         → 同 topic 新旧矛盾 → 标记 conflict 待裁决

    │        │             → 评审小组 (23) 回 REVIEW_RESULT
    │        ├─ pass   → 入库（定级存储）
    │        └─ reject → 降级 Archive
    ├─ 6. 定级存储         → importance 高 → Level1，中 → Level2，低 → Archive
    └─ 7. 返回确认         → 回 MEMORY_SUMMARY_ACK（含最终评级）


本管线只做 Memory 写（commit 归 main，memory_manager 不做 commit）。

V0.2 实现原则: 分类/评级/去重全部确定性化（纯 Python，可立即跑，不受环境阻塞）。
高价值经验走 23 评审: 挂起 pending_reviews/ → REVIEW_REQUEST → REVIEW_RESULT 决定入库/Archive。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .interface import IEventBus
from .types import Event, make_event

from ..memory.memory_manager import (
    MemoryEntry,
    MemoryLevel,
    MemoryManager,
    MemoryType,
    _safe_memory_level,
    _safe_memory_type,
)


@dataclass
class WriteDecision:
    """一条 MEMORY_SUMMARY 的处理结果。"""

    action: str  # "saved" | "duplicate" | "rejected" | "review_pending"
    entry_id: str | None = None
    final_importance: float | None = None
    level: int | None = None
    conflict: bool = False
    reason: str = ""


class MemoryWritePipeline:
    """Memory 写锁 — 事件总线的 memory_manager 消费者 (22  七步流水线)。"""

    def __init__(
        self,
        manager: MemoryManager,
        bus: IEventBus,
        consumer_id: str = "memory_manager",
        review_threshold: float = 0.9,
        pending_root: str | Path = "state/pending_reviews",
        repo_root: str | Path | None = None,
        watermark_path: str | Path | None = None,
    ):
        self.manager = manager
        self.bus = bus
        self.consumer_id = consumer_id
        self.review_threshold = review_threshold
        self.pending_root = Path(pending_root)

        #   到现在"的工作流。per (source, project) 水位持久化 (重启不丢)。
        #   自动汇报只带 workflow_to_seq → from = 水位+1 → 处理完推进水位。
        self.watermark_path = Path(watermark_path) if watermark_path \
            else Path(pending_root).parent / "memory_watermarks.json"
        self._watermarks: dict[str, int] = self._load_watermarks()
        # M8 (2026-08-06): 条目索引缓存 — 避免每次 _find_similar/_find_conflict
        # 都 rglob 全量扫描 O(n·m) SequenceMatcher。缓存按文件数失效。

        #   event.project 落位 (项目自己的 memory/) → 索引缓存按 base_path 键化,
        #   避免跨项目交替消费时索引串库。
        self._index_cache: dict[str, dict] = {}
        self._index_file_count: dict[str, int] = {}


    # ── 项目记忆落位 (2026-08-16 用户拍板) ─────────────────
    #
    # memory agent 没有的时候要自己建: MEMORY_SUMMARY 带 project (路径) →
    # 写入该项目自己的 memory/ 目录 (MemoryManager 构造即自动建全目录结构,
    # 首次有记忆时自举); project 为空 (全局 worker / 框架级) → 框架根 memory。
    # 配套读取侧 (memory_read / compact 注入 / API memory 面板) 早已按项目隔离,
    # 此前只有写入固定框架根 → 项目记忆全部堆在主项目库 (ARM101 实测: 记忆
    # 入主项目库, 项目自身 memory 恒空, agent 查无实据转而摸主项目知识)。
    def _manager_for(self, event: Event) -> MemoryManager:
        project = str(getattr(event, "project", "") or "").strip()
        if project:
            return MemoryManager(base_path=str(Path(project) / "memory"))
        return self.manager

    # ── 入口: 串行消费队列 ────────────────────────────────

    def drain(self, limit: int = 20) -> int:
        """消费一批事件（MEMORY_SUMMARY → 七步流水线; REVIEW_RESULT → 评审落库），返回处理数。

        at-least-once: 处理成功的 ack 推进游标；失败（rejected/校验不过）
        用 ack(failed=True) 标记，防止头阻塞。
        非本管线的广播事件（如 REVIEW_REQUEST）不 ack 不标 failed —
        否则会破坏全局 status，真正的消费者（Scheduler/评审小组）读不到。
        """
        events = self.bus.consume(self.consumer_id,
                                  capabilities={"memory"},
                                  event_types={"MEMORY_SUMMARY", "REVIEW_RESULT"}, limit=limit)
        processed = 0
        for evt in events:
            if evt.type == "REVIEW_RESULT":

                try:
                    ok = self.handle_review_result(evt)
                    self.bus.ack(self.consumer_id, evt.id, failed=not ok)
                    processed += 1 if ok else 0
                except Exception as exc:
                    self.bus.ack(self.consumer_id, evt.id, failed=True)
                    self._log_review_failure(evt, exc)
                continue
            if evt.type != "MEMORY_SUMMARY":
                continue
            try:
                decision = self.process(evt)
            except Exception as exc:  # 兜底: 异常不阻塞队列，标记失败留审计
                decision = WriteDecision(
                    action="rejected", reason=f"pipeline error: {exc}")
            # 推进游标 + 标 status（rejected → failed，其余 → done）

            #   MEMORY_SUMMARY): 本流水线是 MEMORY_SUMMARY 的**确定性写库消费者**,
            #   同一事件 memory-manager_N 的 AgentLoop 也要读 (简短收条)。
            #   曾这里正常 ack → status=done → AgentLoop consume 只读 pending →
            #   永远读不到 → 收条消失。改用 keep_pending=True: 只推进本游标,
            #   事件保持 pending 供 AgentLoop 读; 最终由 AgentLoop 正常 ack 收尾
            #   (置 done)。rejected 仍需 failed 标记 (真失败, 不留给 AgentLoop)。

            #   (daemon ev_types 移除, 收条循环根治) — keep_pending 失去意义且有害:
            #   AgentLoop 游标快会抢先置 done → 本流水线读不到 → 记忆不入库。
            #   现唯一消费者 → 直接置 done (正常 ack)。
            self.bus.ack(self.consumer_id, evt.id,
                         failed=(decision.action == "rejected"))
            self._ack_event(evt, decision)
            processed += 1
        return processed

    # ── 七步流水线 ────────────────────────────────────────

    def process(self, event: Event) -> WriteDecision:
        """处理单条 MEMORY_SUMMARY 事件 → 写入决策 ()。

        输入 = agent 简短 summary + workflow 轨迹 (bus seq 区间):
          1.   校验 — summary 必填 (不再要 content/proposed_type/tags/hint)
          1.5 拉轨迹 — [workflow_from_seq, workflow_to_seq] 区间该 agent 的
               tool_start/tool_result/委派/汇报 → 自动 context (轨迹摘要)
          2.   分类 — summary + 轨迹特征 → MemoryType (默认 experience)
          3.   评级 — trigger 基准 (manual 0.6 / auto 0.5) + 因果闭环 + 轨迹成败
          4-7. 去重/冲突/评审/定级/ACK 照旧
        """
        # 1. 解析 & 校验
        payload = event.payload
        summary = str(payload.get("summary") or "").strip()
        if not summary:
            return WriteDecision(action="rejected", reason="summary 为空，丢弃")

        # 1.5 拉工作流轨迹 → 自动 context
        trace = self._fetch_workflow_trace(event)
        context = trace["text"]
        context_hint = str(payload.get("context_hint") or "").strip()
        if context_hint:
            context = f"{context}\n补充: {context_hint}".strip() if context else context_hint

        # 2. 分类 (Manager 从 summary + 轨迹判断; 默认 experience)
        mem_type = self._classify_text(summary, trace)

        # 3. 评级 (Manager 决定最终 importance)
        importance = self._rate_importance(payload, trace)


        #   项目自己的 memory/ (没有就自建), 不再全部堆框架根
        mgr = self._manager_for(event)

        # 4. 去重 (>0.9 判定重复) — 在目标项目库内去重
        dup = self._find_similar(summary, mem_type, threshold=0.9, mgr=mgr)
        if dup is not None:
            return WriteDecision(
                action="duplicate",
                entry_id=dup.id,
                final_importance=importance,
                level=dup.level.value if dup.level else None,
                conflict=False,
                reason=f"与已有条目 {dup.id} 相似度 > 0.9",
            )

        # 5. 冲突检测 (tags 从 summary 自动提取)
        tags = self._candidate_tags(summary)
        conflict_entry = self._find_conflict(summary, mem_type, importance, tags, mgr)
        conflict = conflict_entry is not None


        if mem_type == MemoryType.EXPERIENCE and importance >= self.review_threshold:
            return self._hold_for_review(event, mem_type, importance, conflict_entry,
                                         context, tags)

        # 6. 定级存储
        level = self._level_for(importance)
        entry = MemoryEntry(
            id=self._entry_id(event),
            type=mem_type,
            level=level,
            title=self._title_from(summary),
            content=summary,
            importance=importance,
            confidence=0.6,
            tags=tags[:10],
            metadata={
                "source": event.source,
                "context": context,
                "trigger": payload.get("trigger", "auto"),
                "workflow_from_seq": payload.get("workflow_from_seq"),
                "workflow_to_seq": payload.get("workflow_to_seq"),
                "conflict_with": conflict_entry.id if conflict_entry else None,
            },
        )
        mgr.save(entry)

        return WriteDecision(
            action="saved",
            entry_id=entry.id,
            final_importance=importance,
            level=level.value,
            conflict=conflict,
            reason=f"conflict: {conflict_entry.id}" if conflict else "",
        )

    # ── 流水线步骤实现 ────────────────────────────────────

    def _fetch_workflow_trace(self, event: Event) -> dict:
        """步骤 1.5 (): 拉该 agent 的**增量**工作流轨迹。

        防重复汇报 + 增量窗口 (用户拍板): 自动汇报只带 workflow_to_seq —
        from_seq = 该 agent 水位 (上次汇报推进到的 seq) + 1, 拉取后**推进水位
        到 to_seq** (轨迹消费即推进 — 重复/入库与否不影响, 每段只进一次)。
        manual 可显式带 workflow_from_seq (精选区间) 或只带 context_hint (无区间,
        轨迹为空)。只收集 source/target 涉及该 agent 的事件, 过滤 delta 碎片。
        """
        payload = event.payload
        t = payload.get("workflow_to_seq")
        f = payload.get("workflow_from_seq")
        if not isinstance(f, int):
            f = self._watermarks.get(self._wm_key(event), 0) + 1  # 增量: 上次汇报之后
        empty = {"text": "", "n_tools": 0, "n_errors": 0, "tools": []}
        if not (isinstance(f, int) and isinstance(t, int) and 0 < f <= t):
            return empty
        try:
            # project=None (事件未显式带) → 不过滤 (轨迹事件可能是 None 或 '' —
            # None 与 '' 严格匹配互不命中, 拉全部再按 source 过滤最稳)
            evts = self.bus.list_events(
                after_seq=max(0, f - 1), before_seq=t + 1,
                limit=min(t - f + 200, 500), order="asc",
                include_deltas=False,
                project=event.project if event.project else None)
        except Exception:
            return empty
        lines: list[str] = []
        tools: list[str] = []
        n_errors = 0
        for e in evts:
            if e.source != event.source and e.target != event.source:
                continue
            pl = e.payload if isinstance(e.payload, dict) else {}

            #   evt.type; protocol_type 恒为 "system_event", 取它会漏掉 tool_start
            et = str(e.type or "")
            if et == "tool_start":
                tool = str(pl.get("tool") or "")
                tools.append(tool)
                lines.append(f"→ {tool} (开始)")
            elif et == "tool_result":
                ok = bool(pl.get("success"))
                if not ok:
                    n_errors += 1
                lines.append(f"← {pl.get('tool')} {'成功' if ok else '失败'}")
            elif et == "agent_delegate":
                lines.append(f"⇄ 委派 {pl.get('target_agent') or pl.get('agent') or ''}")
            elif et == "agent_report":
                lines.append(f"📄 汇报 {str(pl.get('content') or '')[:60]}")
        # 轨迹消费即推进水位 — 每段工作流只作为 memory 输入一次 (防重复汇报)
        self._advance_watermark(event, t)
        return {
            "text": "\n".join(lines) if lines else "",
            "n_tools": len(tools),
            "n_errors": n_errors,
            "tools": tools,
        }



    @staticmethod
    def _wm_key(event: Event) -> str:
        """水位 key: per (source, project) — 全局 worker 跨项目各自独立增量。"""
        return f"{event.source}|{event.project or ''}"

    def _advance_watermark(self, event: Event, to_seq: int) -> None:
        """推进该 (source, project) 水位到 to_seq（持久化，重启不丢）。"""
        key = self._wm_key(event)
        if to_seq > self._watermarks.get(key, 0):
            self._watermarks[key] = to_seq
            try:
                self.watermark_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.watermark_path.with_name(self.watermark_path.name + ".tmp")
                tmp.write_text(json.dumps(self._watermarks, ensure_ascii=False),
                               encoding="utf-8")
                tmp.replace(self.watermark_path)
            except OSError:
                pass  # 水位写失败不阻塞消费 (下次会重拉区间, 幂等)

    def _load_watermarks(self) -> dict[str, int]:
        if not self.watermark_path.exists():
            return {}
        try:
            return {k: int(v) for k, v in
                    json.loads(self.watermark_path.read_text(encoding="utf-8")).items()}
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            return {}

    def _classify_text(self, summary: str, trace: dict) -> MemoryType:
        """步骤 2 (): 从 summary + 轨迹判断类型 (确定性启发式)。

        不再依赖 agent 的 proposed_type — 提炼权归 Manager:
          假设: 猜测/可能/假设/也许/待验证
          决策: 决定/选择/采用/不用/权衡/选型
          事实: 配置/用法/参数/结构/接口/路径/版本/安装
          默认: experience (干活总结, 含失败学习)
        """
        text = summary
        if trace.get("tools"):
            text += " " + " ".join(trace["tools"])
        if any(m in text for m in ("假设", "猜测", "可能", "也许", "待验证", "hypothesis")):
            return MemoryType.HYPOTHESIS

        #   会跳过高价值经验评审 (5.5)。决策判断用更强的决策动词。
        if any(m in text for m in ("决定", "选择", "采用", "不用", "权衡", "选型", "决策")):
            return MemoryType.DECISION
        if any(m in text for m in ("配置", "用法", "参数", "结构", "接口", "路径", "版本", "安装", "事实")):
            return MemoryType.FACT
        return MemoryType.EXPERIENCE

    def _rate_importance(self, payload: dict, trace: dict) -> float:
        """步骤 3 (): Manager 定级 — trigger 基准 + 因果闭环 + 轨迹特征。

        不再有 importance_hint (agent 自评天然虚高的根源)。
        基准: manual 0.65 (主动上报 = 自己觉得值得记, 闭环+长文 → 0.9 触达评审阈值)
              auto 0.5 (自动汇报普遍性, 不轻易触发评审)
        加分: summary 因果闭环 (问题→方案) +0.15 / 半闭环 +0.08
              总结有实质信息 (长度) +0.1 封顶; 轨迹有失败 (踩坑) +0.05;
              工具调用多 (实质工作) +0.03
        上限 0.95 可触达评审阈值 (5.5 高价值评审)。
        """
        base = 0.65 if payload.get("trigger") == "manual" else 0.5

        text = str(payload.get("summary", ""))
        has_cause = any(m in text for m in ("原因", "因为", "导致", "cause", "because", "报错", "错误", "失败"))
        has_solution = any(m in text for m in ("方案", "修复", "改成", "解决", "fix", "solution", "改为", "成功"))
        if has_cause and has_solution:
            structure_bonus = 0.15
        elif has_cause or has_solution:
            structure_bonus = 0.08
        else:
            structure_bonus = 0.0

        length_bonus = min(len(text) / 200.0, 1.0) * 0.1
        trace_bonus = (0.05 if trace.get("n_errors", 0) > 0 else 0.0) \
            + (0.03 if trace.get("n_tools", 0) >= 3 else 0.0)

        importance = base + structure_bonus + length_bonus + trace_bonus
        return round(max(0.2, min(0.95, importance)), 3)

    def _build_index(self, mgr: MemoryManager) -> dict[str, tuple[MemoryEntry, float]]:
        """M8: 构建条目索引 (id→(entry, content_len)) — 文件数变化时重建。"""
        idx: dict[str, tuple[MemoryEntry, float]] = {}
        for f in mgr.base_path.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                t = _safe_memory_type(data.get("type"))
                lvl = _safe_memory_level(data.get("level"))
                if t is None or lvl is None:
                    continue
                entry = MemoryEntry(**{**data, "type": t, "level": lvl})
                idx[entry.id] = (entry, float(len(entry.content or "")))
            except (json.JSONDecodeError, TypeError):
                continue
        self._index_file_count[str(mgr.base_path)] = len(idx)
        return idx

    def _get_index(self, mgr: MemoryManager) -> dict[str, tuple[MemoryEntry, float]]:
        """M8: 获取索引 — 缓存命中直接返回, 文件数变化时重建 (按库隔离)。"""
        # 快速文件计数 (只数文件数, 不读内容)
        key = str(mgr.base_path)
        try:
            cur_count = sum(1 for _ in mgr.base_path.rglob("*.json"))
        except OSError:
            cur_count = -1
        if key not in self._index_cache or cur_count != self._index_file_count.get(key, -1):
            self._index_cache[key] = self._build_index(mgr)
        return self._index_cache[key]

    def _find_similar(self, content: str, mem_type: MemoryType,
                      threshold: float, mgr: MemoryManager | None = None) -> MemoryEntry | None:
        """步骤 4: 与已有同 type 条目做文本相似度。> threshold 判定重复。
        M8: 先走索引过滤同 type, 再对候选做 SequenceMatcher (避免每次 rglob 全量扫描)。
        2026-08-16: mgr 指定目标项目库 (默认框架根), 去重只在目标库内做。"""
        mgr = mgr or self.manager
        idx = self._get_index(mgr)
        best: tuple[float, MemoryEntry] | None = None
        for entry, _clen in idx.values():
            if entry.type != mem_type:
                continue
            # M8: 长度差异 > 2x 快速跳过 (SequenceMatcher 代价高)
            clen = len(content)
            if _clen > 0 and (clen > _clen * 2 or _clen > clen * 2):
                continue
            sim = SequenceMatcher(None, content, entry.content or "").ratio()
            if best is None or sim > best[0]:
                best = (sim, entry)
        if best and best[0] >= threshold:
            return best[1]
        return None

    def _find_conflict(self, content: str, mem_type: MemoryType,
                       importance: float, tags: list[str] | None = None,
                       mgr: MemoryManager | None = None) -> MemoryEntry | None:
        """步骤 5: 同 topic（共享 ≥2 有效标签）且内容不同 → 标记冲突待裁决 (22 )。

        42 P5-5 (2026-08-04): 高频"系统性"标签（task_done/external_agent/任务完成等
        每个任务完成必带的审计性标签）会让任意两条任务记录共享 ≥2 标签 → 全员误报
        conflict（目录检查 vs 方案调研被标冲突）。修复: 先统计已有条目中标签出现频率，
        出现于 ≥max(2, 20%) 条目的标签判为系统性剔除，只按剩余"主题性"标签判断同 topic。
        两可时宁可不标（漏标可补救，误标污染检索）。
        M8: 走索引而非 rglob 全量扫描文件。
        2026-08-16: mgr 指定目标项目库 (默认框架根), 冲突只在目标库内判定。
        """
        mgr = mgr or self.manager
        new_tags = set(tags or []) | set(self._candidate_tags(content))
        if len(new_tags) < 2:
            return None
        # M8: 从索引收集同 type 条目 (Archive 除外) + 标签频率
        idx = self._get_index(mgr)
        existing: list[MemoryEntry] = []
        tag_freq: dict[str, int] = {}
        for entry, _clen in idx.values():
            if entry.type != mem_type or entry.level == MemoryLevel.ARCHIVE:
                continue
            existing.append(entry)
            for tag in set(entry.tags):
                tag_freq[tag] = tag_freq.get(tag, 0) + 1
        if not existing:
            return None
        systemic = {tag for tag, n in tag_freq.items()
                    if n >= max(2, int(0.2 * len(existing)))}
        best: tuple[int, MemoryEntry] | None = None
        for entry in existing:
            shared = (new_tags & set(entry.tags)) - systemic
            if len(shared) < 2:
                continue
            text_sim = SequenceMatcher(None, content, f"{entry.title} {entry.content}").ratio()
            # 同 topic + 内容明显不同 + 新条目不更弱 → 保留两条标记冲突
            if text_sim < 0.5 and importance >= entry.importance * 0.8:
                if best is None or len(shared) > best[0]:
                    best = (len(shared), entry)
        return best[1] if best else None

    def _hold_for_review(self, event: Event, mem_type: MemoryType,
                         importance: float,
                         conflict_entry: MemoryEntry | None,
                         context: str, tags: list[str]) -> WriteDecision:
        """步骤 5.5: 高价值经验 → 挂起 pending_reviews/ + 发 REVIEW_REQUEST (23 )。

        不直接入库。评审小组回 REVIEW_RESULT 后由 handle_review_result 定级
        （pass → 入库 / reject → Archive）。pending 文件持久化，防崩溃丢失。

        """
        payload = event.payload
        planned = {
            "id": self._entry_id(event),
            "type": mem_type.value,
            "level": MemoryLevel.CORE.value,      # 预置 L1，评审通过后按此定级
            "title": self._title_from(str(payload.get("summary", ""))),
            "content": str(payload.get("summary", "")),
            "importance": importance,
            "confidence": 0.6,
            "tags": tags[:10],
            "context": context,
            "source": event.source,
            "trigger": payload.get("trigger", "auto"),
            "workflow_from_seq": payload.get("workflow_from_seq"),
            "workflow_to_seq": payload.get("workflow_to_seq"),
            "conflict_with": conflict_entry.id if conflict_entry else None,

            #   自己的 memory/ (曾无 project → 评审结果全落框架根)
            "project": str(getattr(event, "project", "") or ""),
        }
        # 发布 REVIEW_REQUEST（request_id = 事件 id，评审小组回 REVIEW_RESULT 时携带）

        request = self.bus.publish(make_event(
            "REVIEW_REQUEST",
            source=self.consumer_id,
            priority=1,
            capability="review",
            payload={
                "entry": planned,
                "entry_type": mem_type.value,
                "context": context,
                "kb_refs": [],
                "round_limit": 3,
            },
        ))
        self._save_pending(request.id, planned)
        return WriteDecision(
            action="review_pending",
            entry_id=planned["id"],
            final_importance=importance,
            level=MemoryLevel.CORE.value,
            conflict=conflict_entry is not None,
            reason="高价值经验待评审 (23 )",
        )



    def handle_review_result(self, event: Event) -> bool:
        """REVIEW_RESULT: pass → 入库定级 / reject → 降级 Archive。返回是否成功处理。"""
        payload = event.payload
        request_id = payload.get("request_id")
        if not request_id:
            return False
        pending = self._load_pending(request_id)
        if pending is None:
            return False  # pending 文件缺失（崩溃中间态），保守跳过
        planned = pending["entry"]
        verdict = payload.get("verdict", "reject")
        mem_type = _safe_memory_type(planned.get("type")) or MemoryType.EXPERIENCE

        review_meta = {
            "review": {
                "verdict": verdict,
                "votes": payload.get("votes", {}),
                "minority": payload.get("minority", ""),
            },
            "source": planned.get("source"),
            "context": planned.get("context"),
            "trigger": planned.get("trigger"),
            "workflow_from_seq": planned.get("workflow_from_seq"),
            "workflow_to_seq": planned.get("workflow_to_seq"),
        }
        if planned.get("conflict_with"):
            review_meta["conflict_with"] = planned["conflict_with"]

        if verdict == "pass":
            level, confidence = MemoryLevel.CORE, 0.7   # 过评审 → 高置信
        else:
            level, confidence = MemoryLevel.ARCHIVE, 0.3  # 不通过 → 降级 Archive
        entry = MemoryEntry(
            id=planned["id"],
            type=mem_type,
            level=level,
            title=planned.get("title", "memory"),
            content=planned.get("content", ""),
            importance=float(planned.get("importance", 0.5)),
            confidence=confidence,
            tags=list(planned.get("tags", []))[:10],
            metadata=review_meta,
        )

        #   (曾固定框架根); 无项目 (全局 worker) → 框架根
        project = str(planned.get("project") or "").strip()
        target = MemoryManager(base_path=str(Path(project) / "memory")) if project else self.manager
        target.save(entry)
        self._delete_pending(request_id)
        return True

    # ── pending 持久化 ────────────────────────────────────

    def _save_pending(self, request_id: str, planned: dict) -> None:
        """P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃损坏 pending。"""
        self.pending_root.mkdir(parents=True, exist_ok=True)
        path = self.pending_root / f"{request_id}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"entry": planned}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _load_pending(self, request_id: str) -> dict | None:
        path = self.pending_root / f"{request_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _delete_pending(self, request_id: str) -> None:
        (self.pending_root / f"{request_id}.json").unlink(missing_ok=True)

    @staticmethod
    def _log_review_failure(event: Event, exc: Exception) -> None:
        # 简化: 幂等失败由 ack(failed=True) 留审计；后续可接日志系统
        _ = event, exc

    def _ack_event(self, event: Event, decision: WriteDecision) -> None:
        """步骤 7: 回 MEMORY_SUMMARY_ACK。rejected/duplicate 也回（含原因）。"""
        ack_payload: dict[str, Any] = {"orig_event_id": event.id}
        if decision.entry_id:
            ack_payload["entry_id"] = decision.entry_id
        if decision.final_importance is not None:
            ack_payload["final_importance"] = decision.final_importance
        if decision.level is not None:
            ack_payload["level"] = decision.level
        ack_payload["conflict"] = decision.conflict
        if decision.reason:
            ack_payload["reason"] = decision.reason
        self.bus.publish(make_event(
            "MEMORY_SUMMARY_ACK",
            source=self.consumer_id,
            priority=1,
            target=event.source,  # 直连回 source agent
            payload=ack_payload,
            project=event.project,
            #   曾 project='' → 项目隔离 main (project 严格过滤) 跳过 ACK →
            #   415 条永久 pending 孤儿 (main 游标越过永不消费)。继承后 sender
            #   能收到 (静默 ack), 不留孤儿。
        ))

    # ── 工具 ──────────────────────────────────────────────

    @staticmethod
    def _level_for(importance: float) -> MemoryLevel:
        """步骤 6: importance 高 → Level1 (Core)，中 → Level2 (Experience)，低 → Archive。"""
        if importance >= 0.75:
            return MemoryLevel.CORE
        if importance >= 0.5:
            return MemoryLevel.EXPERIENCE
        return MemoryLevel.ARCHIVE

    @staticmethod
    def _candidate_tags(content: str) -> list[str]:
        """从内容里粗提候选 topic 标签（英文词 + 中文双字组）。"""
        import re

        tags: list[str] = []
        for m in re.findall(r"[a-z][a-z0-9_]{2,}", content.lower()):
            if m not in {"the", "and", "for", "with", "this", "that"}:
                tags.append(m)
        chars = re.findall(r"[一-鿿]", content)
        for i in range(len(chars) - 1):
            bigram = chars[i] + chars[i + 1]
            if len(tags) < 12:
                tags.append(bigram)
        return tags[:12]

    @staticmethod
    def _title_from(content: str, max_len: int = 40) -> str:
        first_line = str(content).strip().splitlines()[0] if str(content).strip() else "memory"
        return first_line[:max_len]

    @staticmethod
    def _entry_id(event: Event) -> str:
        """内存条目 id 派生自事件 id（evt_0042 → mem_evt_0042）— 唯一且可追溯。"""
        return f"mem_{event.id}"
