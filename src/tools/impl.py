"""
工具层真实实现 (38 审计 A1) — 独立可测的纯函数，供各 Tool 类 execute() 调用。

把 12 个"待集成"桩替换为真实逻辑:
  - Paper / WebSearch: 真实 API (arxiv / DuckDuckGo, 免费无 key)
  - Plot: matplotlib (本机可用)
  - MetricSummary: 跨 run 指标统计
  - DocRead: PDF(pdfplumber/PyMuPDF) / DOCX(python-docx) — 库缺失时返回 None（工具给出明确错误）
外部 infra (Ros2/IsaacSim/WandB/SLURM/Train/Eval) 在 base.py 内走 CMD_SAFE run_safe 真实命令。
"""

from __future__ import annotations

import json
import re
import statistics
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html import unescape as html_unescape
from pathlib import Path

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"
DDG_API = "https://html.duckduckgo.com/html/"


def _http_get(url: str, timeout: int = 15, headers: dict | None = None) -> str:
    """HTTP GET — 带浏览器 UA (反爬) + 证书失败宽松重试 (本地 Python 证书链问题)。


    CERTIFICATE_VERIFY_FAILED (ssl 证书链缺失) → arxiv 等开放 API 也失败 → 搜索全空。
    """
    req = urllib.request.Request(url, headers=headers or {"User-Agent": _BROWSER_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError:
        # 证书链问题 (本地 Python 环境常见) → 宽松 SSL 重试 (仅本工具网络调用)
        import ssl
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return resp.read().decode("utf-8", errors="replace")


# ═══════════════════════════════════════════════════════════════
# Paper — arxiv / semantic_scholar 真实搜索
# ═══════════════════════════════════════════════════════════════

def arxiv_search(query: str, max_results: int = 10) -> list[dict]:
    """arxiv API 搜索 — 返回论文元数据列表。网络失败 → []。"""
    q = urllib.parse.quote(f'all:"{query}"')
    url = (f"{ARXIV_API}?search_query={q}&start=0&max_results={max_results}"
           f"&sortBy=submittedDate&sortOrder=descending")
    try:
        xml = _http_get(url)
    except Exception:
        return []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    results = []
    for entry in root.findall(f"{{{ATOM_NS}}}entry"):
        title = " ".join((entry.findtext(f"{{{ATOM_NS}}}title") or "").split())
        if not title:
            continue
        authors = [a.findtext(f"{{{ATOM_NS}}}name") or ""
                   for a in entry.findall(f"{{{ATOM_NS}}}author")]
        results.append({
            "title": title,
            "authors": authors,
            "abstract": " ".join((entry.findtext(f"{{{ATOM_NS}}}summary") or "").split()),
            "url": entry.findtext(f"{{{ATOM_NS}}}id") or "",
            "published": (entry.findtext(f"{{{ATOM_NS}}}published") or "")[:10],
            "categories": [c.get("term", "") for c in entry.findall(f"{{{ATOM_NS}}}category")],
            "source": "arxiv",
        })
        if len(results) >= max_results:
            break
    return results


def paper_search(query: str, source: str = "arxiv", max_results: int = 10) -> list[dict]:
    """paper tool 入口 — arxiv 真实搜索（semantic_scholar 免费限流，失败降级 arxiv）。"""
    if source in ("arxiv", "both"):
        papers = arxiv_search(query, max_results)
        if papers:
            return papers
    # semantic_scholar / both 且 arxiv 空 → 尝试 semantic scholar，失败返回 arxiv 结果或 []
    try:
        q = urllib.parse.quote(query)
        url = (f"https://api.semanticscholar.org/graph/v1/paper/search?query={q}"
               f"&limit={min(max_results, 20)}"
               "&fields=title,authors,abstract,externalIds,citationCount,publicationDate")
        data = json.loads(_http_get(url))
        out = []
        for p in data.get("data", []):
            ext = p.get("externalIds") or {}
            out.append({
                "title": p.get("title", ""),
                "authors": [a.get("name", "") for a in p.get("authors", [])],
                "abstract": p.get("abstract") or "",
                "url": f"https://arxiv.org/abs/{ext['ArXiv']}" if ext.get("ArXiv") else "",
                "published": (p.get("publicationDate") or "")[:10],
                "categories": [],
                "citation_count": p.get("citationCount", 0),
                "source": "semantic_scholar",
            })
        if out:
            return out
    except Exception:
        pass
    return papers if source == "both" else []


# ═══════════════════════════════════════════════════════════════
# WebSearch — DuckDuckGo Instant Answer (免费无 key)
# ═══════════════════════════════════════════════════════════════

def duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
    """DuckDuckGo HTML 搜索 — 免费无 key, 返回真实搜索结果 (标题/URL/摘要)。


    定义类问题返回结构化答案, 普通查询 (新闻/论文/资料) 恒空 → web_search 报"无结果"
    → LLM 无法联网。改 HTML 端点 (html.duckduckgo.com/html/) 解析真实结果。失败 → []。
    """
    url = f"{DDG_API}?q={urllib.parse.quote(query)}"
    try:

        req = urllib.request.Request(url, headers={
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml",
        })
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
    except Exception:
        return []
    results = []
    # 每个结果块: <div class="result results_links..."> ... </div>
    for block in html.split('class="result results_links')[1:]:
        block = block[:4000]  # 截断单块防脏数据
        m = re.search(r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        href, title_html = m.group(1), m.group(2)
        # DDG 跳转链接 //duckduckgo.com/l/?uddg=<encoded> → 解出真实 URL
        uddg = re.search(r"[?&]uddg=([^&]+)", href)
        url_real = urllib.parse.unquote(uddg.group(1)) if uddg else href
        if url_real.startswith("//"):
            url_real = "https:" + url_real
        title = re.sub(r"<[^>]+>", "", title_html)
        sn_m = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        snippet = re.sub(r"<[^>]+>", "", sn_m.group(1)) if sn_m else ""
        results.append({
            "title": html_unescape(title).strip()[:120],
            "url": url_real.strip(),
            "snippet": html_unescape(snippet).strip()[:300],
        })
        if len(results) >= max_results:
            break
    return results


# ═══════════════════════════════════════════════════════════════
# WebSearch — DDG + Bing 双引擎 (2026-08-09)
# ═══════════════════════════════════════════════════════════════

_BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def bing_search(query: str, max_results: int = 5) -> list[dict]:
    """Bing HTML 搜索 — 免费无 key, 反爬宽容, 国内可达。

    web_search 双引擎: DDG 失败/空时 fallback Bing。失败 → []。"""
    url = f"https://www.bing.com/search?q={urllib.parse.quote(query)}&setlang=zh-hans"
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": _BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        })
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
    except Exception:
        return []
    results = []
    # 结果块: <li class="b_algo"> <h2><a href="URL">Title</a></h2> <p>Snippet</p>
    for block in html.split('<li class="b_algo"')[1:]:
        block = block[:3000]
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url_real, title_html = m.group(1), m.group(2)
        title = re.sub(r"<[^>]+>", "", title_html)
        sn_m = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        snippet = re.sub(r"<[^>]+>", "", sn_m.group(1)) if sn_m else ""
        results.append({
            "title": html_unescape(title).strip()[:120],
            "url": url_real.strip(),
            "snippet": html_unescape(snippet).strip()[:300],
        })
        if len(results) >= max_results:
            break
    return results


def parallel_search(query: str, max_results: int = 5) -> list[dict]:
    """Parallel MCP Web Search (search.parallel.ai/mcp) — 无 key 公开服务。


    稳定无反爬 (DDG/Bing HTML 端点 IP 限流严重)。MCP JSON-RPC tools/call → 结果 JSON。"""
    payload = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "web_search", "arguments": {
            "objective": query,
            "search_queries": [query],
            "session_id": "py-websearch",
            "model_name": "deepseek",
        }},
    }
    try:
        req = urllib.request.Request(
            "https://search.parallel.ai/mcp",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "User-Agent": _BROWSER_UA},
        )
        resp = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        data = json.loads(resp)
        text = data["result"]["content"][0]["text"]
        inner = json.loads(text)
    except Exception:
        return []
    results = []
    for r in inner.get("results", []):
        title = r.get("title", "")
        if not title:
            continue
        results.append({
            "title": title[:120],
            "url": r.get("url", ""),
            "snippet": " ".join(r.get("excerpts") or [])[:300],
        })
        if len(results) >= max_results:
            break
    return results


def wikipedia_search(query: str, max_results: int = 5) -> list[dict]:
    """Wikipedia API 搜索 — 开放 API 无反爬 (知识类查询兜底)。失败 → []。"""
    url = ("https://zh.wikipedia.org/w/api.php?action=query&list=search"
           f"&srsearch={urllib.parse.quote(query)}&format=json&srlimit={max_results}"
           "&utf8=1")
    try:
        data = json.loads(_http_get(url, timeout=15))
    except Exception:
        return []
    results = []
    for item in data.get("query", {}).get("search", []):
        title = item.get("title", "")
        if not title:
            continue
        results.append({
            "title": title[:120],
            "url": f"https://zh.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            "snippet": re.sub(r"<[^>]+>", "", item.get("snippet", ""))[:300],
        })
        if len(results) >= max_results:
            break
    return results


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """多引擎联网搜索 (2026-08-09): Parallel (主, 无 key 稳定) → DDG/Bing (限流备用)
    → arxiv (科研论文) → Wikipedia (知识)。

    Parallel 是 OpenCode 内置 web search 同款后端 (旧普通对话联网用的就是它), 无 key 无反爬。"""
    for fn in (parallel_search, duckduckgo_search, bing_search):
        try:
            results = fn(query, max_results)
            if results:
                return results
        except Exception:
            continue
    # 科研场景: arxiv 论文搜索 (开放 API)
    try:
        papers = arxiv_search(query, max_results)
        if papers:
            return [{
                "title": p["title"][:120],
                "url": p["url"],
                "snippet": p["abstract"][:300],
            } for p in papers]
    except Exception:
        pass
    # 知识类: Wikipedia (开放 API)
    return wikipedia_search(query, max_results)


# ═══════════════════════════════════════════════════════════════
# MetricSummary — 跨 run 指标统计
# ═══════════════════════════════════════════════════════════════

def _load_run_metrics(run: str) -> dict:
    """从 run 加载指标 — 支持 <path>/metrics.json | <path>.json | 内联 JSON。"""
    p = Path(run)
    for cand in (p / "metrics.json", p.with_suffix(".json"), p):
        try:
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            continue
    try:
        data = json.loads(run)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def summarize_metrics(runs: list[str], metrics: list[str]) -> dict:
    """跨 run 汇总每个指标的 mean/std/min/max。runs 为空/无数据 → 空摘要。"""
    metric_values: dict[str, list[float]] = {}
    loaded: list[dict] = []
    for run in runs:
        m = _load_run_metrics(run)
        if m:
            loaded.append(m)

    target = metrics or sorted({k for m in loaded for k in m.keys()})
    for metric in target:
        values = []
        for m in loaded:
            v = m.get(metric)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                values.append(float(v))
        if not values:
            continue
        metric_values[metric] = {
            "mean": round(statistics.mean(values), 4),
            "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }
    return {"runs": len(loaded), "metrics": metric_values}


# ═══════════════════════════════════════════════════════════════
# DocRead — PDF / DOCX 文本提取 (库缺失 → None，调用方给明确错误)
# ═══════════════════════════════════════════════════════════════

def pdf_to_text(path: str, max_pages: int = 20) -> str | None:
    """PDF → 文本。无 pdf 库 → None。"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        doc = fitz.open(path)
        pages = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            pages.append(page.get_text())
        return "\n".join(pages)
    try:
        import pdfplumber
    except ImportError:
        return None
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages[:max_pages])


def docx_to_text(path: str) -> str | None:
    """DOCX → 文本。无 python-docx → None。"""
    try:
        from docx import Document
    except ImportError:
        return None
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text)


# ═══════════════════════════════════════════════════════════════
# Plot — matplotlib 绘图 (本机已装)
# ═══════════════════════════════════════════════════════════════

def plot(data: str, x: str, y: str, kind: str = "line",
         title: str = "", output: str = "") -> dict:
    """从数据文件画图 → 保存 PNG。返回 {path, series} 或 {"error": ...}。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _load_tabular(data)
    if not rows:
        return {"error": f"无法从 {data} 解析数据 (需 CSV/JSON，含列 {x}, {y})"}
    xs = [r.get(x) for r in rows]
    ys = [r.get(y) for r in rows]
    if all(v is None for v in xs) or all(v is None for v in ys):
        return {"error": f"数据中找不到列 x='{x}' 或 y='{y}'"}

    from src.paths import PROJECT_ROOT
    out_path = output or str(PROJECT_ROOT / "plots" / f"{kind}_{Path(data).stem}.png")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    if kind == "scatter":
        plt.scatter(xs, ys)
    elif kind == "bar":
        plt.bar(range(len(ys)), ys)
        plt.xticks(range(len(xs)), [str(v)[:12] for v in xs], rotation=45)
    elif kind == "hist":
        plt.hist([v for v in ys if isinstance(v, (int, float))])
    else:  # line
        plt.plot(xs, ys, marker="o" if len(xs) < 30 else None)
    plt.xlabel(str(x))
    plt.ylabel(str(y))
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return {"path": out_path, "series": len(xs)}


def _load_tabular(path: str) -> list[dict]:
    """解析 CSV/JSON 数据文件为行 dict 列表。"""
    p = Path(path)
    try:
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list) and all(isinstance(r, dict) for r in data):
                return data
            if isinstance(data, dict):
                return [data]
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    import csv
    import io
    try:
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        # 数值列转 float
        for row in rows:
            for k, v in list(row.items()):
                try:
                    row[k] = float(v)
                except (ValueError, TypeError):
                    pass
        return rows
    except Exception:
        return []
