"""Research Radar + Session Browser 测试"""
import sys, json, tempfile, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.research_radar.scan import ScanAgent, ScanResult
from src.research_radar.filter import FilterAgent, FilteredPaper
from src.research_radar.deep_read import DeepReadAgent, DeepReadNote
from src.research_radar.adopt import AdoptBridge, AdoptResult
from src.server.session_browser import SessionBrowser, SessionSnapshot, SearchResult


EMPTY_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"/>
"""


class _NoLlmSvc:
    """不可用 LLM service — 强制走启发式/模板（测试离线确定性）。"""

    def available(self):
        return False


def test_scan_agent_mock():
    # 注入假 http_get → 不发真实网络（真实 arxiv 解析见 test_scan_parse_arxiv_atom）
    agent = ScanAgent(sources=["arxiv"],
                      http_get=lambda url, timeout: EMPTY_ARXIV_XML)
    results = agent.scan_week(query_terms=["agent memory"], max_results=10)
    assert isinstance(results, list), "scan_week 应返回 list"
    for r in results:
        assert "title" in r
        assert "abstract" in r


ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <title>Novel Agent Memory Architecture</title>
    <id>http://arxiv.org/abs/2607.12345v1</id>
    <author><name>Alice</name></author>
    <summary>We propose a new agent memory system for robot planning.</summary>
    <published>2026-07-28T00:00:00Z</published>
    <category term="cs.AI"/>
  </entry>
</feed>
"""


def test_scan_parse_arxiv_atom():
    """真实 arxiv Atom XML → ScanResult 解析 (验证 XML 解析逻辑, 非网络)"""
    agent = ScanAgent(sources=["arxiv"])
    papers = agent._parse_arxiv(ATOM_XML, max_results=5)
    assert len(papers) == 1
    assert papers[0]["title"] == "Novel Agent Memory Architecture"
    assert papers[0]["authors"] == ["Alice"]
    assert papers[0]["published_date"] == "2026-07-28"
    assert "cs.AI" in papers[0]["categories"]
    assert papers[0]["url"].startswith("http")


def test_scan_arxiv_uses_https():
    """arxiv API URL 走 https (Windows 证书降级场景, 2026-08-03 修)"""
    import src.research_radar.scan as scan_mod
    # https 统一 unverified context 不抛证书错 (不真发请求, 只验证代码路径)
    assert scan_mod.ARXIV_API.startswith("https://")
    captured: list[str] = []

    def fake_get(url: str, timeout: int) -> str:
        captured.append(url)
        return ATOM_XML

    agent = ScanAgent(sources=["arxiv"], http_get=fake_get)
    papers = agent._arxiv_search("robot", "20260720000000", 5)
    assert len(papers) == 1  # 假响应解析成功 → 说明 URL 构造 + parse 全通
    assert captured and "https://export.arxiv.org" in captured[0]
    assert "search_query=" in captured[0]
    assert "submittedDate" in captured[0]

    assert "all:robot" in captured[0], "all: 冒号被编码成 %3A → arxiv 返回空"


def test_arxiv_date_filter_formats():
    """ 2026-08-03: date_from 8 位补 000000, 14 位直接用 (20 位格式坏 → arxiv 恒 0)"""
    captured: list[str] = []
    agent = ScanAgent(sources=["arxiv"], http_get=lambda url, t: (captured.append(url), ATOM_XML)[1])
    agent._arxiv_search("robot", "20260720", 5)          # 8 位
    assert "submittedDate%3A%5B20260720000000" in captured[0], "8 位日期未补 000000"
    captured.clear()
    agent._arxiv_search("robot", "20260720000000", 5)    # 14 位
    assert "20260720000000" in captured[0]
    # 不能出现 20 位日期 (8+6 位再补 000000 的 bug)
    assert "20260720000000000000" not in captured[0]


def test_filter_agent_score():
    agent = FilterAgent(weights={"Agent / Memory": 0.25, "Robotics": 0.15})
    papers = [
        {"id": "1", "title": "Novel Agent Memory Architecture for Robotics",
         "authors": ["A"], "abstract": "We propose a new agent memory system using retrieval augmented generation for robot task planning.",
         "source": "arxiv", "url": "http://x", "published_date": "2026-07-30",
         "categories": ["cs.AI", "cs.RO"], "citation_count": 42},
        {"id": "2", "title": "Quantum Computing Applications",
         "authors": ["B"], "abstract": "Quantum algorithms for cryptography.",
         "source": "arxiv", "url": "http://y", "published_date": "2026-07-29",
         "categories": ["quant-ph"], "citation_count": 10},
    ]
    filtered = agent.filter_and_rank(papers, min_score=0.5, max_papers=10)
    assert len(filtered) >= 1
    assert filtered[0].id == "1"  # higher relevance


def test_filter_relevance_score():
    agent = FilterAgent()
    paper = {"id": "x", "title": "Agent Memory for Robotics",
             "authors": [], "abstract": "We use agent memory and retrieval for robot manipulation.",
             "source": "arxiv", "url": "", "published_date": "",
             "categories": ["cs.RO"], "citation_count": 30}
    filtered = agent.filter_and_rank([paper], min_score=0)
    assert len(filtered) == 1
    assert filtered[0].relevance_score > 0


def test_deep_read_note():
    # 注入不可用 service → 走启发式，不打真实 API（LLM 提取见 test_deep_read_llm_extraction）
    agent = DeepReadAgent(service=_NoLlmSvc())
    paper = {"id": "p1", "title": "Test Paper", "abstract": "We propose a novel method for VLA. Results achieve SOTA.", "url": "http://x"}
    note = agent.read(paper)
    assert note.title == "Test Paper"
    assert len(note.key_contribution) > 0
    assert len(note.method_summary) > 0


def test_adopt_bridge():
    import tempfile, os
    d = tempfile.mkdtemp()
    try:
        papers_dir = Path(d) / "research_kb" / "papers"
        papers_dir.mkdir(parents=True)
        (papers_dir / "2026-W31-001.md").write_text(
            "# Test Paper\n\nKey contribution: A novel method.\n", encoding="utf-8")

        bridge = AdoptBridge(radar_kb_dir=str(Path(d) / "research_kb"),
                             projects_base=d)
        result = bridge.adopt("2026-W31-001", "test_project", "testing", "Agent")
        assert result.success is True
        assert len(result.fingerprint) == 16

        # check adopted.log
        log = (Path(d) / "research_kb" / "adopted.log").read_text()
        assert "2026-W31-001" in log
        assert "test_project" in log
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def test_session_browser_search():
    import tempfile, shutil
    d = tempfile.mkdtemp()
    try:
        mem_dir = Path(d) / "memory"
        mem_dir.mkdir()
        (mem_dir / "test.json").write_text(json.dumps({
            "id": "m1", "title": "Architecture Decision",
            "content": "Use event-driven architecture for agent runtime",
            "type": "decision", "level": 1, "source_session": "session-1",
            "created_at": "2026-08-01", "tags": ["architecture"],
        }), encoding="utf-8")

        browser = SessionBrowser(d)
        results = browser.search("event-driven")
        assert len(results) >= 1
        assert results[0].match_type == "memory"

        decisions = browser.extract_decisions()
        assert len(decisions) >= 1
        assert decisions[0]["title"] == "Architecture Decision"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_session_browser_list():
    import tempfile, shutil
    d = tempfile.mkdtemp()
    try:
        mem_dir = Path(d) / "memory"
        mem_dir.mkdir()
        (mem_dir / "m1.json").write_text(json.dumps({
            "id": "m1", "title": "Test Memory", "content": "content",
            "source_session": "session-2026-08-01", "created_at": "2026-08-01",
            "updated_at": "2026-08-01", "level": 2, "tags": [],
        }), encoding="utf-8")

        browser = SessionBrowser(d)
        sessions = browser.list_sessions()
        assert len(sessions) >= 1
        detail = browser.get_session_detail("session-2026-08-01")
        assert len(detail["memories"]) >= 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_scan_result_dataclass():
    r = ScanResult(id="1", title="T", authors=["A"], abstract="abs",
                   source="arxiv", url="http://x", published_date="2026-08-01")
    assert r.id == "1"
    assert r.citation_count == 0


# ═══════════════════════════════════════════════════════════
# 38 审计 A3 — 真实 arxiv scan / LLM deep_read / 双频调度
# ═══════════════════════════════════════════════════════════

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2607.00001v1</id>
    <title>  A Test Paper on Agent Memory   </title>
    <author><name>Alice</name></author>
    <author><name>Bob</name></author>
    <summary> We propose a new agent framework with memory. Results show +20% on benchmarks. </summary>
    <published>2026-07-20T00:00:00Z</published>
    <category term="cs.AI"/>
  </entry>
</feed>
"""


def test_scan_parse_arxiv_atom_v2():
    """真实 arxiv API 的 Atom XML 解析（替换 _mock_search 的核心）"""
    from src.research_radar.scan import ScanAgent as _SA
    results = _SA._parse_arxiv(SAMPLE_ARXIV_XML, 5)
    assert len(results) == 1
    r = results[0]
    assert r["title"] == "A Test Paper on Agent Memory"  # 空白归一化
    assert r["authors"] == ["Alice", "Bob"]
    assert r["source"] == "arxiv"
    assert r["published_date"] == "2026-07-20"
    assert r["categories"] == ["cs.AI"]


def test_scan_arxiv_search_injected_http():
    """_search_source('arxiv') 走真实解析而非 mock"""
    from src.research_radar.scan import ScanAgent as _SA
    agent = _SA(sources=["arxiv"], http_get=lambda url, timeout: SAMPLE_ARXIV_XML)
    results = agent._search_source("arxiv", "agent memory", "20260701", 5)
    assert len(results) == 1
    assert results[0]["url"].startswith("http://arxiv.org/abs/")


def test_scan_network_failure_returns_empty():
    """网络失败 → []，不崩流水线"""
    from src.research_radar.scan import ScanAgent as _SA
    def boom(url, timeout):
        raise OSError("no network")
    agent = _SA(sources=["arxiv"], http_get=boom)
    assert agent._search_source("arxiv", "x", "20260701", 5) == []


def test_deep_read_llm_extraction():
    """LLM 可用 → 结构化字段来自 LLM"""
    llm_json = (
        '{"key_contribution": "提出了分层记忆架构", '
        '"method_summary": "用检索增强的上下文管理", '
        '"key_results": "长任务成功率 +20%", '
        '"limitations": "只验证了单智能体场景", '
        '"relevance_assessment": "与科研 agent 记忆层高度相关", '
        '"potential_ideas": "可迁移到 DemoLab 的任务规划"}'
    )

    class _StubSvc:
        def available(self):
            return True

        def complete(self, messages, tools=None, temperature=0.7, max_tokens=4096, on_chunk=None, on_reasoning=None):
            from src.model_adapter.base import ModelResponse
            return ModelResponse(content=llm_json)

    agent = DeepReadAgent(service=_StubSvc())
    note = agent._extract_structured("Test Paper", "abstract", "full text")
    assert note.key_contribution == "提出了分层记忆架构"
    assert note.potential_ideas == "可迁移到 DemoLab 的任务规划"


def test_deep_read_llm_bad_output_falls_back():
    """LLM 输出非 JSON → 回退启发式"""
    class _StubBad:
        def available(self):
            return True

        def complete(self, messages, tools=None, temperature=0.7, max_tokens=4096, on_chunk=None, on_reasoning=None):
            from src.model_adapter.base import ModelResponse
            return ModelResponse(content="这是自然语言回答，不是JSON")

    agent = DeepReadAgent(service=_StubBad())
    note = agent._extract_structured("A Novel Transformer", "We propose X that improves Y.", "...")
    assert note.key_contribution  # 回退成功


def test_radar_schedule_weekly_on_monday():
    """双频调度: 周一 → 周报跑一次; 同周期重复 drain 去重"""
    from datetime import datetime as _dt
    from src.research_radar.scheduler import RadarSchedule

    class _FakeRadar:
        def __init__(self):
            self.weekly_calls = 0
            self.monthly_calls = 0

        def run_weekly(self, label):
            self.weekly_calls += 1

        def run_monthly(self, label):
            self.monthly_calls += 1

    radar = _FakeRadar()
    sched = RadarSchedule(radar=radar, weekly_day=0, monthly_day=1)
    assert sched.drain(now=_dt(2026, 8, 3)) == 1   # 2026-08-03 是周一 (weekday=0)
    assert sched.drain(now=_dt(2026, 8, 3)) == 0   # 同周期不重复
    assert radar.weekly_calls == 1
    assert radar.monthly_calls == 0


def test_radar_schedule_monthly_and_offday():
    """双频调度: 1号 → 月报; 非调度日 → 不跑"""
    from datetime import datetime as _dt
    from src.research_radar.scheduler import RadarSchedule

    class _FakeRadar2:
        def __init__(self):
            self.weekly_calls = 0
            self.monthly_calls = 0

        def run_weekly(self, label):
            self.weekly_calls += 1

        def run_monthly(self, label):
            self.monthly_calls += 1

    radar = _FakeRadar2()
    sched = RadarSchedule(radar=radar, weekly_day=0, monthly_day=1)
    assert sched.drain(now=_dt(2026, 8, 1)) == 1   # 2026-08-01 是 1 号
    assert radar.monthly_calls == 1
    assert radar.weekly_calls == 0

    sched2 = RadarSchedule(radar=_FakeRadar2(), weekly_day=0, monthly_day=1)
    assert sched2.drain(now=_dt(2026, 8, 5)) == 0  # 周三非调度日


def test_filtered_paper_dataclass():
    p = FilteredPaper(id="1", title="T", authors=[], abstract="a", source="arxiv",
                      url="", published_date="", categories=[], citation_count=0,
                      relevance_score=4.2, relevance_reason="matches robotics",
                      topics=["Robotics"], deep_read_candidate=True)
    assert p.relevance_score == 4.2
    assert p.deep_read_candidate is True


if __name__ == "__main__":
    import traceback
    tests = [
        ("test_scan_agent_mock", test_scan_agent_mock),
        ("test_filter_agent_score", test_filter_agent_score),
        ("test_filter_relevance_score", test_filter_relevance_score),
        ("test_deep_read_note", test_deep_read_note),
        ("test_adopt_bridge", test_adopt_bridge),
        ("test_session_browser_search", test_session_browser_search),
        ("test_session_browser_list", test_session_browser_list),
        ("test_scan_result_dataclass", test_scan_result_dataclass),
        ("test_filtered_paper_dataclass", test_filtered_paper_dataclass),
    ]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✅ {name}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'🏆' if failed == 0 else '⚠️'}  Radar+Browser: {passed}/{passed+failed} passed")
    sys.exit(failed)
