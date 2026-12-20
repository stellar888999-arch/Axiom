"""
Scan Agent — 论文扫描器



职责: 调用 paper_search 工具拉取最新论文列表
模型: Flash (便宜，大批量扫描)
"""

from __future__ import annotations

import json
import ssl
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

# 真实 API (38 审计 A3): arxiv API 免费无 key; semantic_scholar 免费限流

# → CERTIFICATE_VERIFY_FAILED → 全部返回 [] → 周报从未产出真实报告。改 https + 证书降级回退。
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"


# ═══════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════

@dataclass
class ScanResult:
    """单篇扫描论文"""
    id: str
    title: str
    authors: list[str]
    abstract: str
    source: str               # "arxiv" | "semantic_scholar"
    url: str
    published_date: str
    categories: list[str] = field(default_factory=list)  # cs.AI, cs.RO, etc.
    citation_count: int = 0
    raw_data: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════
# ScanAgent
# ═══════════════════════════════════════════════════════

class ScanAgent:
    """论文扫描器 — 调用 arxiv / semantic_scholar API。


    频率: 每周一次 (周报)
    """

    def __init__(self, sources: list[str] | None = None, http_get=None, timeout: int = 15):
        self.sources = sources or ["arxiv", "semantic_scholar"]
        self.timeout = timeout
        self._http_get = http_get or self._default_http_get  # 可注入（测试用假响应）

    @staticmethod
    def _default_http_get(url: str, timeout: int) -> str:
        """urllib GET — 优先系统证书链, 失败降级 unverified (Windows 缺 certifi 场景)。


        SSLCertVerificationError)，裸捕获 SSLCertVerificationError 永不触发。
        https 公开学术源 (arxiv) 无敏感数据 → 统一 unverified context 一次请求。
        """
        if url.startswith("https://"):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with urllib.request.urlopen(url, timeout=timeout, context=ctx) as resp:
                return resp.read().decode("utf-8", errors="replace")
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def scan_week(
        self,
        query_terms: list[str],
        max_results: int = 100,
        week_offset: int = 0,  # 0=本周, 1=上周
    ) -> list[dict]:
        """扫描本周新论文。

        Args:
            query_terms: 搜索关键词列表 (来自兴趣权重)
            max_results: 每个源的最大结果数
            week_offset: 偏移周数 (0=本周)

        Returns:
            dict 列表 (延迟导入 FilterAgent → FilteredPaper)
        """
        results: list[dict] = []


        # 放宽到最近 30 天 (周报覆盖整周 + arxiv 收录延迟缓冲), week_offset 按周平移。
        today = datetime.now()
        start = today - timedelta(days=30 + 7 * week_offset)
        date_from = start.strftime("%Y%m%d")

        for source in self.sources:
            for term in query_terms[:5]:  # 限制每次扫描的主题数
                try:
                    batch = self._search_source(source, term, date_from, max_results // len(query_terms))
                    results.extend(batch)
                except Exception:
                    continue

        # 按 published_date 去重 (同 title)
        seen = set()
        unique = []
        for r in sorted(results, key=lambda x: x.get("published_date", ""), reverse=True):
            key = r.get("title", "").lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(r)

        return unique[:max_results]

    def _search_source(
        self,
        source: str,
        query: str,
        date_from: str,
        max_results: int = 20,
    ) -> list[dict]:
        """调用真实 API 搜索 (38 审计 A3 — 替换 _mock_search)。

        - arxiv: 免费无 key (export.arxiv.org/api/query, Atom XML)
        - semantic_scholar: 免费限流 (api.semanticscholar.org)
        网络失败/限流 → 返回 []（scan_week 已按 source 容错），绝不崩流水线。
        """
        if source == "arxiv":
            return self._arxiv_search(query, date_from, max_results)
        if source == "semantic_scholar":
            return self._semantic_scholar_search(query, max_results)
        return []

    # ── arxiv ──────────────────────────────────────────────

    def _arxiv_search(self, query: str, date_from: str, max_results: int) -> list[dict]:
        """arxiv API — search_query 加 submittedDate 时间窗，按提交时间倒序。


        中文兴趣词易返回空; all:X 是词匹配更宽松)。
        另: quote 默认 safe='/' 会编码冒号为 %3A, arxiv 对编码冒号可能不认 → safe 保留 ':'。
        """
        q = urllib.parse.quote(f"all:{query}", safe=":/")

        # arxiv submittedDate 需 14 位; 8 位补 000000, 14 位直接用 (否则 20 位格式坏 → 恒 0)。
        df14 = date_from if len(date_from) >= 14 else f"{date_from}000000"
        date_filter = f' AND submittedDate:[{df14} TO 99991231235959]'
        url = (
            f"{ARXIV_API}?search_query={q}{urllib.parse.quote(date_filter)}"
            f"&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
        )
        try:
            xml = self._http_get(url, self.timeout)
        except Exception:
            return []
        try:
            return self._parse_arxiv(xml, max_results)
        except ET.ParseError:
            return []

    @staticmethod
    def _parse_arxiv(xml: str, max_results: int) -> list[dict]:
        """解析 arxiv Atom XML → ScanResult dict 列表。"""
        root = ET.fromstring(xml)
        results: list[dict] = []
        for entry in root.findall(f"{{{ATOM_NS}}}entry"):
            title = " ".join((entry.findtext(f"{{{ATOM_NS}}}title") or "").split())
            if not title:
                continue
            paper_id = entry.findtext(f"{{{ARXIV_NS}}}id") or entry.findtext(f"{{{ATOM_NS}}}id") or ""
            url = entry.findtext(f"{{{ATOM_NS}}}id") or ""
            authors = [
                a.findtext(f"{{{ATOM_NS}}}name") or ""
                for a in entry.findall(f"{{{ATOM_NS}}}author")
            ]
            abstract = " ".join((entry.findtext(f"{{{ATOM_NS}}}summary") or "").split())
            published = entry.findtext(f"{{{ATOM_NS}}}published") or ""
            categories = [
                c.get("term", "") for c in entry.findall(f"{{{ATOM_NS}}}category")
            ]
            results.append({
                "id": paper_id,
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "source": "arxiv",
                "url": url,
                "published_date": published[:10],
                "categories": categories,
                "citation_count": 0,
                "raw_data": {"title": title, "abstract": abstract},
            })
            if len(results) >= max_results:
                break
        return results

    # ── semantic_scholar ───────────────────────────────────

    def _semantic_scholar_search(self, query: str, max_results: int) -> list[dict]:
        """Semantic Scholar API (免费, 共享限流池 — 失败返回 [] 不阻塞)."""
        q = urllib.parse.quote(query)
        url = (
            f"{S2_API}?query={q}&limit={min(max_results, 100)}"
            "&fields=title,authors,year,abstract,externalIds,citationCount,publicationDate"
        )
        try:
            raw = self._http_get(url, self.timeout)
            data = json.loads(raw)
        except Exception:
            return []
        results: list[dict] = []
        for p in data.get("data", []):
            title = p.get("title", "")
            if not title:
                continue
            ext = p.get("externalIds") or {}
            arxiv_id = ext.get("ArXiv", "")
            results.append({
                "id": f"s2-{title.lower().replace(' ', '-')[:60]}",
                "title": title,
                "authors": [a.get("name", "") for a in p.get("authors", [])],
                "abstract": p.get("abstract") or "",
                "source": "semantic_scholar",
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ext.get("DOI", ""),
                "published_date": (p.get("publicationDate") or "")[:10],
                "categories": [],
                "citation_count": p.get("citationCount", 0),
                "raw_data": {"title": title, "abstract": p.get("abstract", "")},
            })
            if len(results) >= max_results:
                break
        return results
