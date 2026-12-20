"""
E4 — Session 历史浏览器

跨 session 搜索 + 恢复历史对话/决策。
后端: 扫描 memory/ 和 tasks/ 目录，构建 session 时间线。
前端可嵌入为独立面板。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════

@dataclass
class SessionSnapshot:
    """一个 session 的快照摘要"""
    session_id: str
    date: str
    duration_min: int = 0
    message_count: int = 0

    # 摘要
    summary: str = ""
    key_decisions: list[str] = field(default_factory=list)
    memory_changes: int = 0       # 本 session 修改了多少 Memory 条目
    tasks_completed: list[str] = field(default_factory=list)
    tasks_failed: list[str] = field(default_factory=list)

    # 文件变更
    files_modified: list[str] = field(default_factory=list)
    tools_called: dict[str, int] = field(default_factory=dict)  # tool_name → count


@dataclass
class SearchResult:
    """一条搜索结果"""
    session_id: str
    match_type: str       # "memory" | "task" | "decision" | "file"
    match_content: str    # 匹配到的文本片段
    context: str          # 上下文 (前后文)
    timestamp: str
    relevance: float = 1.0


# ═══════════════════════════════════════════════════════
# Session Browser
# ═══════════════════════════════════════════════════════

class SessionBrowser:
    """Session 历史浏览器 — 跨 session 搜索 + 时间线。

    数据源:
    - memory/*.json — Memory 条目 (含 source_session 字段)
    - tasks/*.json — Task 记录
    - git log — 文件变更历史
    - knowledge_base/ — 知识库变更
    """

    def __init__(self, project_root: str = "."):
        self.root = Path(project_root)
        self.memory_dir = self.root / "memory"
        self.tasks_dir = self.root / "tasks"
        self.kb_dir = self.root / "knowledge_base"

    # ═══════════════════════════════════════════════════
    # Session 列表 & 时间线
    # ═══════════════════════════════════════════════════

    def list_sessions(self, limit: int = 50) -> list[SessionSnapshot]:
        """列出所有 session 摘要 (按时间倒序)"""
        sessions: dict[str, SessionSnapshot] = {}

        # 从 Memory 条目提取 session 信息
        if self.memory_dir.exists():
            for f in self.memory_dir.rglob("*.json"):
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    sid = data.get("source_session", "unknown")
                    if sid not in sessions:
                        sessions[sid] = SessionSnapshot(
                            session_id=sid,
                            date=data.get("created_at", "")[:10],
                        )
                    sessions[sid].memory_changes += 1
                except (json.JSONDecodeError, OSError):
                    continue

        # 从 tasks 补充
        tasks_file = self.tasks_dir / "tasks.json"
        if tasks_file.exists():
            try:
                tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
                for t in tasks:
                    sid = t.get("source_session", "")
                    if sid and sid in sessions:
                        if t.get("status") == "done":
                            sessions[sid].tasks_completed.append(t.get("title", ""))
                        elif t.get("status") == "failed":
                            sessions[sid].tasks_failed.append(t.get("title", ""))
            except (json.JSONDecodeError, OSError):
                pass

        # 从 KB 文件 git 历史补充
        sessions.update(self._scan_kb_sessions())

        # 排序
        result = sorted(sessions.values(), key=lambda s: s.date, reverse=True)
        return result[:limit]

    def _scan_kb_sessions(self) -> dict[str, SessionSnapshot]:
        """从 KB 文件的 git log 提取 session 信息"""
        sessions: dict[str, SessionSnapshot] = {}
        if not self.kb_dir.exists():
            return sessions

        for f in self.kb_dir.rglob("*.md"):
            try:
                content = f.read_text(encoding="utf-8", errors="replace")
                # 查找 "最后验证: YYYY-MM-DD" 模式
                m = re.search(r'最后验证[：:]\s*(\d{4}-\d{2}-\d{2})', content)
                if m:
                    date = m.group(1)
                    sid = f"kb-{date}"
                    if sid not in sessions:
                        sessions[sid] = SessionSnapshot(
                            session_id=sid, date=date,
                            summary=f"KB update: {f.stem}",
                        )
                    sessions[sid].files_modified.append(f.name)
            except OSError:
                continue

        return sessions

    def get_session_detail(self, session_id: str) -> dict:
        """获取单个 session 的详细信息"""
        detail: dict[str, Any] = {
            "session_id": session_id,
            "memories": [],
            "tasks": [],
            "kb_changes": [],
        }

        # Memory 条目
        if self.memory_dir.exists():
            for f in self.memory_dir.rglob("*.json"):
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    if data.get("source_session") == session_id:
                        detail["memories"].append({
                            "title": data.get("title", ""),
                            "type": data.get("type", ""),
                            "level": data.get("level", 0),
                        })
                except (json.JSONDecodeError, OSError):
                    continue

        # KB 文件 (按日期匹配)
        kb_date = session_id.replace("kb-", "")
        if self.kb_dir.exists():
            for f in self.kb_dir.rglob("*.md"):
                try:
                    content = f.read_text(encoding="utf-8", errors="replace")
                    if kb_date in content[:500]:
                        detail["kb_changes"].append(f.name)
                except OSError:
                    continue

        return detail

    # ═══════════════════════════════════════════════════
    # 全文搜索
    # ═══════════════════════════════════════════════════

    def search(self, query: str, limit: int = 20) -> list[SearchResult]:
        """跨 session 全文搜索。

        搜索范围:
        - Memory 条目标题+内容
        - Task 标题+描述
        - KB 文件内容
        """
        results: list[SearchResult] = []
        query_lower = query.lower()
        keywords = query_lower.split()

        # 搜索 Memory
        if self.memory_dir.exists():
            for f in self.memory_dir.rglob("*.json"):
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    title = data.get("title", "")
                    content_text = data.get("content", "")
                    full_text = f"{title} {content_text}"

                    score = sum(1 for kw in keywords if kw in full_text.lower())
                    if score > 0:
                        snippet = self._extract_snippet(full_text, query_lower)
                        results.append(SearchResult(
                            session_id=data.get("source_session", ""),
                            match_type="memory",
                            match_content=title[:100],
                            context=snippet,
                            timestamp=data.get("updated_at", ""),
                            relevance=score / len(keywords),
                        ))
                except (json.JSONDecodeError, OSError):
                    continue

        # 搜索 KB
        if self.kb_dir.exists():
            for f in self.kb_dir.rglob("*.md"):
                try:
                    content = f.read_text(encoding="utf-8", errors="replace")
                    score = sum(1 for kw in keywords if kw in content.lower())
                    if score > 0:
                        snippet = self._extract_snippet(content, query_lower)
                        results.append(SearchResult(
                            session_id=f"kb-{f.stem}",
                            match_type="knowledge_base",
                            match_content=f.name,
                            context=snippet,
                            timestamp="",
                            relevance=score / len(keywords) * 0.8,  # KB 匹配稍低权重
                        ))
                except OSError:
                    continue

        # 排序
        results.sort(key=lambda r: r.relevance, reverse=True)
        return results[:limit]

    def _extract_snippet(self, text: str, query: str, window: int = 80) -> str:
        """提取包含搜索词的文本片段"""
        idx = text.lower().find(query)
        if idx < 0:
            return text[:window * 2]
        start = max(0, idx - window)
        end = min(len(text), idx + len(query) + window)
        snippet = text[start:end]
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(text) else ""
        return f"{prefix}{snippet}{suffix}"

    # ═══════════════════════════════════════════════════
    # 决策提取
    # ═══════════════════════════════════════════════════

    def extract_decisions(self, session_id: str = "") -> list[dict]:
        """从 Memory 中提取决策记录 (type=decision)"""
        decisions = []
        if not self.memory_dir.exists():
            return decisions

        for f in self.memory_dir.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if data.get("type") == "decision":
                    if not session_id or data.get("source_session") == session_id:
                        decisions.append({
                            "title": data.get("title", ""),
                            "content": data.get("content", ""),
                            "date": data.get("created_at", ""),
                            "session": data.get("source_session", ""),
                            "importance": data.get("importance", 0.5),
                        })
            except (json.JSONDecodeError, OSError):
                continue

        decisions.sort(key=lambda d: d["date"], reverse=True)
        return decisions

    # ═══════════════════════════════════════════════════
    # 恢复建议
    # ═══════════════════════════════════════════════════

    def suggest_restore(self, query: str) -> list[dict]:
        """搜索相关的历史 context，建议恢复到当前 session"""
        results = self.search(query, limit=10)
        suggestions = []
        for r in results:
            suggestions.append({
                "type": r.match_type,
                "title": r.match_content,
                "context": r.context,
                "session": r.session_id,
                "relevance": r.relevance,
                "action": f"Load context from session '{r.session_id}'",
            })
        return suggestions
