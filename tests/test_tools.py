"""工具层 — 38 审计 A1 测试: 12 桩真实实现 + ToolRegistry 接线"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.base import (
    ToolRegistry, PaperTool, PlotTool, MetricSummaryTool, DocReadTool,
    Ros2Tool, WebSearchTool,
)
from src.tools.impl import summarize_metrics, arxiv_search


# ═══════════════════════════════════════════════════════════
# MetricSummary — 跨 run 统计 (自包含, 离线)
# ═══════════════════════════════════════════════════════════

def test_metric_summary_tool():
    d = tempfile.mkdtemp()
    try:
        r1 = os.path.join(d, "run1"); os.makedirs(r1)
        Path(r1, "metrics.json").write_text(json.dumps({"acc": 0.9, "loss": 0.1}), encoding="utf-8")
        r2 = os.path.join(d, "run2"); os.makedirs(r2)
        Path(r2, "metrics.json").write_text(json.dumps({"acc": 0.8, "loss": 0.2}), encoding="utf-8")

        result = MetricSummaryTool().execute(runs=[r1, r2], metrics=["acc", "loss"])
        assert result.success, result.error
        acc = result.output["metrics"]["acc"]
        assert acc["mean"] == 0.85
        assert acc["min"] == 0.8 and acc["max"] == 0.9
        assert result.output["runs"] == 2
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_metric_summary_no_runs_fails():
    result = MetricSummaryTool().execute(runs=[])
    assert result.success is False
    assert "runs" in result.error


# ═══════════════════════════════════════════════════════════
# Plot — matplotlib 真实绘图 (本机已装)
# ═══════════════════════════════════════════════════════════

def test_plot_tool_line():
    d = tempfile.mkdtemp()
    try:
        csv_path = os.path.join(d, "data.csv")
        Path(csv_path).write_text("epoch,loss\n1,0.5\n2,0.3\n3,0.2\n", encoding="utf-8")
        out = os.path.join(d, "out.png")
        result = PlotTool().execute(data=csv_path, x="epoch", y="loss", output=out)
        assert result.success, result.error
        assert os.path.exists(out)
        assert os.path.getsize(out) > 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_plot_tool_missing_column():
    d = tempfile.mkdtemp()
    try:
        csv_path = os.path.join(d, "data.csv")
        Path(csv_path).write_text("epoch,loss\n1,0.5\n", encoding="utf-8")
        result = PlotTool().execute(data=csv_path, x="epoch", y="nope")
        assert result.success is False
        assert "找不到" in result.error or "nope" in result.error
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ═══════════════════════════════════════════════════════════
# DocRead — md 可用; PDF 缺库 → 明确错误 (非"待集成")
# ═══════════════════════════════════════════════════════════

def test_doc_read_md():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "note.md")
        Path(p).write_text("# Hello\ncontent here", encoding="utf-8")
        result = DocReadTool().execute(path=p)
        assert result.success
        assert "Hello" in result.output
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_doc_read_pdf_real_extraction():
    """fitz 已装 → PDF 真实提取文本 (38 A1, 非占位)"""
    import fitz
    d = tempfile.mkdtemp()
    try:
        pdf_path = os.path.join(d, "real.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello PDF World")
        doc.save(pdf_path)
        doc.close()
        result = DocReadTool().execute(path=pdf_path)
        assert result.success, result.error
        assert "Hello PDF World" in result.output
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_doc_read_invalid_pdf_clear_error():
    """非法 PDF → 明确错误，不含'待集成'占位"""
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "x.pdf")
        Path(p).write_bytes(b"%PDF-1.4\nnot a real pdf")
        result = DocReadTool().execute(path=p)
        assert result.success is False
        assert "待集成" not in result.error
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_doc_read_docx_no_library(monkeypatch):
    """Simulate a missing optional dependency even on a developer machine."""
    import sys
    monkeypatch.setitem(sys.modules, "docx", None)
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "x.docx")
        Path(p).write_bytes(b"PK\x03\x04 fake docx")
        result = DocReadTool().execute(path=p)
        assert result.success is False
        assert "python-docx" in result.error
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ═══════════════════════════════════════════════════════════
# 外部 infra 工具 — 优雅错误而非占位
# ═══════════════════════════════════════════════════════════

def test_ros2_tool_graceful_error():
    """ros2 未装 → error (executable not found), 不是'待集成'占位"""
    result = Ros2Tool().execute(op="node list")
    assert result.success is False
    assert result.error




def test_web_search_no_query():
    result = WebSearchTool().execute()
    assert result.success is False
    assert "query" in result.error


def test_paper_tool_no_query():
    result = PaperTool().execute()
    assert result.success is False
    assert "query" in result.error


# ═══════════════════════════════════════════════════════════
# ToolRegistry — 真实 execute (生产入口 /api/tools/execute)
# ═══════════════════════════════════════════════════════════

def test_tool_registry_unknown_tool():
    result = ToolRegistry.execute("no_such_tool")
    assert result.success is False
    assert "Unknown tool" in result.error


def test_tool_registry_executes_registered():
    """已注册工具真实可执行 (不抛异常)"""
    assert "paper" in ToolRegistry.list_tools()
    assert "plot" in ToolRegistry.list_tools()
    assert "metric_summary" in ToolRegistry.list_tools()
    assert "doc_read" in ToolRegistry.list_tools()
    result = ToolRegistry.execute("metric_summary", runs=[], metrics=[])
    assert result.success is False  # runs 空 → 明确错误
    assert "runs" in result.error


# ═══════════════════════════════════════════════════════════
# impl — arxiv 解析 (离线: 注入 XML)
# ═══════════════════════════════════════════════════════════

def test_arxiv_search_network_failure_returns_empty(monkeypatch):
    """arxiv_search 网络失败 → [] 不崩 (注入 _http_get 抛异常 — 曾真发 arxiv 网络请求,
    名带 offline 却依赖公网, 断网/超时就挂)。"""
    import src.tools.impl as impl

    def _boom(url):
        raise OSError("offline")
    monkeypatch.setattr(impl, "_http_get", _boom)
    assert arxiv_search("__nonexistent_query_zzz__") == []


def test_summarize_metrics_direct():
    d = tempfile.mkdtemp()
    try:
        r = os.path.join(d, "run.json")
        Path(r).write_text(json.dumps({"acc": 0.5, "loss": 1.0}), encoding="utf-8")
        summary = summarize_metrics([r], ["acc", "loss"])
        assert summary["runs"] == 1
        assert summary["metrics"]["acc"]["mean"] == 0.5
        assert summary["metrics"]["loss"]["max"] == 1.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  ✅ {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'🏆' if failed == 0 else '⚠️'}  Tools: {passed}/{passed + failed} passed")
    sys.exit(failed)
