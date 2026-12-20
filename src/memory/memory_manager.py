"""
Memory Manager — 长期记忆管理

四级分层:
  Level 0 (core/):   Project Overview — 启动必读
  Level 1 (core/):   Core Knowledge — 按任务加载
  Level 2 (experience/): Experience Memory — 问题→原因→方案
  Level 3 (archive/): Archive — 原始日志、废弃方案

每个 Memory 条目:
  type:     fact | experience | decision | hypothesis
  importance: 0-1
  confidence: 0-1
  reference:  file_path (关联源文件)
"""

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class MemoryType(Enum):
    FACT = "fact"
    EXPERIENCE = "experience"
    DECISION = "decision"
    HYPOTHESIS = "hypothesis"


class MemoryLevel(Enum):
    OVERVIEW = 0   # 启动必读
    CORE = 1       # 按任务加载
    EXPERIENCE = 2 # 经验记忆
    ARCHIVE = 3    # 历史数据


@dataclass
class MemoryEntry:
    """一条记忆单元"""

    id: str
    type: MemoryType
    level: MemoryLevel
    title: str
    content: str
    importance: float = 0.5  # 0-1
    confidence: float = 0.5  # 0-1
    tags: list[str] = field(default_factory=list)
    reference: str | None = None  # 关联的文件路径
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryQueryResult:
    entries: list[MemoryEntry]
    total: int
    query_time_ms: float


def _safe_memory_type(value: Any) -> MemoryType | None:
    """安全转换 type → MemoryType。无效值返回 None（不抛 ValueError 崩溃）。"""
    if isinstance(value, str):
        try:
            return MemoryType(value)
        except ValueError:
            return None
    return value


def _safe_memory_level(value: Any) -> MemoryLevel | None:
    """安全转换 level → MemoryLevel。无效值返回 None。"""
    if isinstance(value, int):
        try:
            return MemoryLevel(value)
        except ValueError:
            return None
    return value


class MemoryManager:
    """
    Memory 系统核心。

    存储后端: 文件系统 (JSON) — V0.1 阶段不引入数据库。
    后续可替换为向量数据库或 SQLite。
    """

    def __init__(self, base_path: str | Path = "memory"):
        self.base_path = Path(base_path)
        self._ensure_dirs()
        # 🔒 确定性索引 (F-GAP-32, 2026-08-10): 倒排 + IDF + 内存缓存。
        #   绝不做 RAG/向量 (用户拍板) — 纯 Python 确定性检索。
        self._index_cache: dict | None = None
        self._index_file_count: int = -1

    def _ensure_dirs(self) -> None:
        for d in ["core", "experience/failures", "experience/solutions",
                   "experience/experiments", "knowledge/papers",
                   "knowledge/notes", "archive/history"]:
            (self.base_path / d).mkdir(parents=True, exist_ok=True)

    # ── 写入 ──────────────────────────────────────────────

    def _serialize(self, obj: Any) -> Any:
        """将 MemoryEntry 转为 JSON 兼容的 dict"""
        if hasattr(obj, "__dataclass_fields__"):
            return {k: self._serialize(v) for k, v in asdict(obj).items()}
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, datetime):
            return obj.isoformat()
        return obj

    def save(self, entry: MemoryEntry) -> None:
        """保存一条记忆

        P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃/断电损坏记忆文件。
        """
        entry.updated_at = datetime.now().isoformat()
        filepath = self._path_for(entry)
        data = self._serialize(entry)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp = filepath.with_name(filepath.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(filepath)

    def update(self, result: Any, task: Any) -> None:
        """从任务结果中提取并更新 Memory（AgentController 的回调入口）"""
        # 自动生成一条 fact 类型的记忆
        task_id = getattr(task, "id", "unknown")
        task_title = getattr(task, "title", "unknown")
        task_result = str(result)[:500] if result else "no result"

        entry = MemoryEntry(
            id=f"task_{task_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            type=MemoryType.FACT,
            level=MemoryLevel.EXPERIENCE,
            title=f"Task Result: {task_title}",
            content=task_result,
            importance=0.7,
            tags=["auto", f"task:{task_id}"],
        )
        self.save(entry)

    # ── 读取 ──────────────────────────────────────────────

    def retrieve(self, task: Any) -> dict[str, Any]:
        """根据任务加载相关上下文（AgentController 的回调入口）"""
        context_keys = getattr(task, "context_keys", [])
        context: dict[str, Any] = {
            "project_overview": self._load_level(MemoryLevel.OVERVIEW),
            "task_context": {},
        }

        for key in context_keys:
            entries = self.query(tags=[key])
            if entries.entries:
                context["task_context"][key] = [e.content for e in entries.entries]

        return context

    def _load_level(self, level: MemoryLevel) -> list[dict]:
        """加载指定级别的全部记忆"""
        dir_map = {
            MemoryLevel.OVERVIEW: self.base_path / "core",
            MemoryLevel.CORE: self.base_path / "core",
            MemoryLevel.EXPERIENCE: self.base_path / "experience",
            MemoryLevel.ARCHIVE: self.base_path / "archive",
        }
        base = dir_map.get(level, self.base_path / "core")
        entries = []
        for f in base.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                entries.append(data)
            except (json.JSONDecodeError, OSError):
                continue
        return entries

    # ── 查询 ──────────────────────────────────────────────

    def query(
        self,
        keywords: list[str] | str | None = None,
        tags: list[str] | None = None,
        mem_type: MemoryType | None = None,
        min_importance: float = 0.0,
        limit: int = 10,
    ) -> MemoryQueryResult:
        """检索记忆 — 🔒 F-GAP-32 (2026-08-10): 确定性索引 (倒排 + IDF + 缓存)。

        曾: 每次 rglob 全量扫描 + 逐条读文件 + 关键词包含打分
          → ① 磁盘全扫 (条目多/文件大时慢) ② 中文检索弱 (单字符迭代 bug:
            memory_read 传字符串 → `for kw in keywords` 按字符迭代 → 近似无过滤)
        现在: 内存索引 (文件数变化时重建, M8 模式) —
          - 分词: 英文词 + 中文双字组 (与 pipeline._candidate_tags 同规则)
          - 倒排表: 词 → 条目; 查询只扫命中条目
          - IDF 权重: 高频噪音词 (怎么/匹配/问题) 降权, 稀有主题词 (joint_positions) 加权
          - 标题命中 ×2 权重; level 分级权重 + importance 加权不变
        绝不做 RAG/向量检索 (用户拍板) — 纯 Python 确定性。
        """
        start = datetime.now()
        level_weight = {MemoryLevel.OVERVIEW: 1.5, MemoryLevel.CORE: 1.0,
                        MemoryLevel.EXPERIENCE: 0.5, MemoryLevel.ARCHIVE: 0.0}
        idx = self._ensure_index()
        # keywords 归一化: 字符串 (memory_read 传整个 query) → 分词成词列表
        kws = self._normalize_keywords(keywords)
        scored: list[tuple[float, MemoryEntry]] = []
        candidates: list[MemoryEntry] = []

        if kws:
            # 候选生成: 倒排精确命中 (快) ∪ 倒排 miss 词的子串兜底 —
            #   🔴 查询词粒度可能 ≠ 索引词 (短语 "消息格式" / 词根 "joint"→"joint_positions"),
            #   倒排 miss 就子串扫描 (条目少, O(N×kw) 可接受; 打分仍走 IDF)
            seen: set[str] = set()
            for kw in kws:
                eids = idx["inverted"].get(kw)
                if eids:
                    for eid in eids:
                        if eid not in seen:
                            seen.add(eid)
                            candidates.append(idx["entries"][eid])
                else:
                    for eid, entry in idx["entries"].items():
                        if eid in seen:
                            continue
                        low = f"{entry.title} {entry.content}".lower()
                        if kw.lower() in low:
                            seen.add(eid)
                            candidates.append(entry)
        else:
            candidates = list(idx["entries"].values())

        n_total = idx["N"]
        for entry in candidates:
            # 过滤
            if min_importance > 0 and entry.importance < min_importance:
                continue
            if mem_type and entry.type != mem_type:
                continue
            if tags and not any(t in entry.tags for t in tags):
                continue
            score = 0.0
            if kws:
                eid = entry.id
                low_text = f"{entry.title} {entry.content}".lower()
                # 命中 = 倒排精确 或 子串包含 (兼容词根/短语查询)
                hits = [kw for kw in kws
                        if eid in idx["inverted"].get(kw, ())
                        or kw.lower() in low_text]
                if not hits:
                    continue
                # IDF 加权: Σ idf(kw) × (标题命中 2.0 / 内容命中 1.0)
                title_terms = idx["titles"].get(eid, ())
                for kw in hits:
                    df = idx["df"].get(kw, 1)
                    idf = math.log((n_total + 1) / (df + 1)) + 1.0
                    w = 2.0 if kw in title_terms else 1.0
                    score += idf * w
            # 分级加权: 高层 (启动必读/核心) 优先于低层 (经验/存档) — 42 P5-17
            score += level_weight.get(entry.level, 0.0)
            score += entry.importance * 0.5
            scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [e for _, e in scored[:limit]]
        elapsed = (datetime.now() - start).total_seconds() * 1000
        return MemoryQueryResult(entries=results, total=len(scored), query_time_ms=elapsed)

    # ── 🔒 F-GAP-32: 确定性索引 (倒排 + IDF, 非 RAG) ────────

    @staticmethod
    def _extract_terms(text: str, limit: int = 40) -> tuple[str, ...]:
        """分词: 英文词 + 中文双字组 (与 pipeline._candidate_tags 同规则, 确定性)。"""
        s = (text or "").lower()
        terms: list[str] = []
        for m in re.findall(r"[a-z][a-z0-9_]{2,}", s):
            if m not in {"the", "and", "for", "with", "this", "that"}:
                terms.append(m)
        chars = re.findall(r"[一-鿿]", s)
        for i in range(len(chars) - 1):
            if len(terms) >= limit:
                break
            terms.append(chars[i] + chars[i + 1])
        return tuple(terms)

    def _build_index(self) -> dict:
        """一次 rglob 构建: entries / inverted (词→条目id) / df / titles / N。"""
        entries: dict[str, MemoryEntry] = {}
        inverted: dict[str, set[str]] = {}
        titles: dict[str, set[str]] = {}
        for f in self.base_path.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                t = _safe_memory_type(data.get("type"))
                lvl = _safe_memory_level(data.get("level"))
                if t is None or lvl is None:
                    continue
                data["type"] = t
                data["level"] = lvl
                entry = MemoryEntry(**data)
                entries[entry.id] = entry
                title_terms = set(self._extract_terms(entry.title))
                titles[entry.id] = title_terms
                for term in set(self._extract_terms(f"{entry.title} {entry.content}")):
                    inverted.setdefault(term, set()).add(entry.id)
            except (json.JSONDecodeError, TypeError):
                continue
        return {
            "entries": entries,
            "inverted": inverted,
            "df": {term: len(ids) for term, ids in inverted.items()},
            "titles": titles,
            "N": len(entries),
        }

    def _ensure_index(self) -> dict:
        """索引缓存 — 文件数变化时重建 (M8 模式)。"""
        try:
            cur = sum(1 for _ in self.base_path.rglob("*.json"))
        except OSError:
            cur = -1
        if self._index_cache is None or cur != self._index_file_count:
            self._index_cache = self._build_index()
            self._index_file_count = cur
        return self._index_cache

    @staticmethod
    def _normalize_keywords(keywords: Any) -> list[str]:
        """keywords 归一化 — 字符串 (memory_read 传整个 query) → 分词词列表。
        🔴 曾直接迭代字符串 → 按单字符匹配 → 中文近似无过滤 (检索失效)。"""
        if not keywords:
            return []
        if isinstance(keywords, str):
            return [t for t in MemoryManager._extract_terms(keywords) if t]
        return [str(k) for k in keywords if str(k).strip()]

    # ── 维护 ──────────────────────────────────────────────

    def deduplicate(self, threshold: float = 0.85, dry_run: bool = False) -> int:
        """去重：找到内容高度相似(>threshold)的条目，保留最新的。

        使用 SequenceMatcher 进行文本相似度比较。
        策略:
        - 同 level + 同 type 的条目两两比较
        - title+content 拼接后计算相似度
        - 相似度 > threshold → 保留 importance 更高的，删除另一条
        - 返回删除的条目数

        Args:
            threshold: 文本相似度阈值 (0.0-1.0)，高于此值视为重复
            dry_run: 如果 True，只报告不删除
        """
        from difflib import SequenceMatcher

        # 收集所有条目
        all_entries: list[tuple[Path, MemoryEntry]] = []
        for f in self.base_path.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                # 反序列化枚举（无效值跳过该条，不崩溃）
                t = _safe_memory_type(data.get("type"))
                lvl = _safe_memory_level(data.get("level"))
                if t is None or lvl is None:
                    continue
                data["type"] = t
                data["level"] = lvl
                entry = MemoryEntry(**data)
                all_entries.append((f, entry))
            except (json.JSONDecodeError, TypeError):
                continue

        # 按 (level, type) 分组，每组内部比较
        removed = 0
        n = len(all_entries)

        for i in range(n):
            f_i, e_i = all_entries[i]
            if not f_i.exists():
                continue  # 已经被删了

            for j in range(i + 1, n):
                f_j, e_j = all_entries[j]
                if not f_j.exists():
                    continue

                # 只在同 level + 同 type 的比较 (减少 O(n²) 开销)
                if e_i.level != e_j.level or e_i.type != e_j.type:
                    continue

                text_i = f"{e_i.title} {e_i.content}"
                text_j = f"{e_j.title} {e_j.content}"
                sim = SequenceMatcher(None, text_i, text_j).ratio()

                if sim >= threshold:
                    # 保留 importance 更高的，同 importance 保留更新的
                    if e_i.importance > e_j.importance:
                        to_remove = f_j
                    elif e_j.importance > e_i.importance:
                        to_remove = f_i
                    else:
                        # 相同 importance → 保留更新的
                        to_remove = f_i if e_i.updated_at < e_j.updated_at else f_j

                    if not dry_run:
                        to_remove.unlink(missing_ok=True)
                    removed += 1

        return removed

    def cleanup_archive(self, days: int = 90) -> int:
        """清理过期归档数据"""
        cutoff = datetime.now().timestamp() - days * 86400
        removed = 0
        archive_dir = self.base_path / "archive"
        if archive_dir.exists():
            for f in archive_dir.rglob("*.json"):
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    removed += 1
        return removed

    def _path_for(self, entry: MemoryEntry) -> Path:
        """根据 level 和 type 确定存储路径"""
        level_dir = {
            MemoryLevel.OVERVIEW: "core",
            MemoryLevel.CORE: "core",
            MemoryLevel.EXPERIENCE: f"experience/{entry.type.value}s",
            MemoryLevel.ARCHIVE: "archive/history",
        }
        subdir = level_dir.get(entry.level, "core")
        return self.base_path / subdir / f"{entry.id}.json"


# ── Memory 索引 ──────────────────────────────────────────────


class MemoryIndex:
    """
    轻量级内存索引，加速查询。

    索引维度:
    - tag → [entry_id, ...]         (精确匹配)
    - keyword → [(entry_id, score)]  (TF-IDF 风格计分)
    - level → [entry_id, ...]        (按级别)
    - full-text 搜索缓存             (加速重复查询)

    启动时 build()，后续增量更新。
    """

    def __init__(self, manager: MemoryManager):
        self.manager = manager
        self._tag_index: dict[str, list[str]] = {}       # tag → [entry_id, ...]
        self._level_index: dict[int, list[str]] = {}      # level → [entry_id, ...]
        self._keyword_index: dict[str, dict[str, int]] = {}  # keyword → {entry_id: freq}
        self._entry_cache: dict[str, dict] = {}            # entry_id → data (快速读取)
        self._built = False

    def build(self) -> None:
        """扫描全部 JSON 文件构建全量索引"""
        self._tag_index.clear()
        self._level_index.clear()
        self._keyword_index.clear()
        self._entry_cache.clear()

        for f in self.manager.base_path.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                entry_id = data.get("id", f.stem)

                # 缓存
                self._entry_cache[entry_id] = data

                # Tag 索引
                for tag in data.get("tags", []):
                    self._tag_index.setdefault(tag, []).append(entry_id)

                # Level 索引
                level = data.get("level", 1)
                if isinstance(level, int):
                    self._level_index.setdefault(level, []).append(entry_id)

                # 关键词索引: 从 title + content 提取词干
                text = f"{data.get('title', '')} {data.get('content', '')}"
                for word in self._tokenize(text):
                    if word not in self._keyword_index:
                        self._keyword_index[word] = {}
                    self._keyword_index[word][entry_id] = \
                        self._keyword_index[word].get(entry_id, 0) + 1

            except (json.JSONDecodeError, OSError):
                continue

        self._built = True

    def _tokenize(self, text: str) -> list[str]:
        """简单的英文/中文混合分词"""
        import re
        # 英文: 转小写 + 按非字母数字分割
        # 中文: 按双字组合
        words = []
        text_lower = text.lower()

        # 英文词
        eng_words = re.findall(r'[a-z][a-z0-9_]{1,}', text_lower)
        words.extend(eng_words)

        # 中文双字组合 (bigram)
        chinese_chars = re.findall(r'[一-鿿]', text)
        for i in range(len(chinese_chars) - 1):
            words.append(chinese_chars[i] + chinese_chars[i + 1])

        # 去停用词
        stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or', 'not',
            'this', 'that', 'it', 'with', 'from', 'by', 'as', 'has', 'have',
        }
        return [w for w in words if w not in stop_words]

    def search_by_tag(self, tag: str) -> list[str]:
        """精确 tag 匹配"""
        return self._tag_index.get(tag, [])

    def search_by_level(self, level: int) -> list[str]:
        """按 Memory Level 查询"""
        return self._level_index.get(level, [])

    def search_text(self, query: str, limit: int = 20) -> list[tuple[str, float]]:
        """全文搜索 — 返回 [(entry_id, relevance_score), ...]

        按 TF-IDF 风格计分: 匹配到的关键词频率 × 逆文档频率
        """
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: dict[str, float] = {}
        total_docs = max(1, len(self._entry_cache))

        for token in query_tokens:
            postings = self._keyword_index.get(token, {})
            idf = __import__('math').log(total_docs / max(1, len(postings)))

            for entry_id, tf in postings.items():
                scores[entry_id] = scores.get(entry_id, 0) + tf * idf

        # 按分数降序
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:limit]

    def get_entry(self, entry_id: str) -> dict | None:
        """读取单个条目（从缓存）"""
        return self._entry_cache.get(entry_id)

    def add_entry(self, filepath: Path) -> None:
        """增量添加一条新索引（不重建全量）"""
        try:
            data = json.loads(filepath.read_text(encoding="utf-8"))
            entry_id = data.get("id", filepath.stem)
            self._entry_cache[entry_id] = data
            for tag in data.get("tags", []):
                self._tag_index.setdefault(tag, []).append(entry_id)
            level = data.get("level", 1)
            if isinstance(level, int):
                self._level_index.setdefault(level, []).append(entry_id)
        except (json.JSONDecodeError, OSError):
            pass

    def remove_entry(self, entry_id: str) -> None:
        """从索引中移除一条"""
        self._entry_cache.pop(entry_id, None)
        for tag_list in self._tag_index.values():
            if entry_id in tag_list:
                tag_list.remove(entry_id)
        for level_list in self._level_index.values():
            if entry_id in level_list:
                level_list.remove(entry_id)

    def is_built(self) -> bool:
        return self._built

    def rebuild(self) -> None:
        """重建索引 (等价于 build)"""
        self.build()
