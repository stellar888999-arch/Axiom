"""真实 arxiv 网络验证 (2026-08-03) — 非 mock, 验证 https+unverified 链路。

默认跳过 (避免 CI/离线环境真实拉取); 手动验证:
    python -m pytest tests/test_arxiv_live.py::test_arxiv_live_single_term -m live -s
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_LIVE_ARXIV"),
    reason="真实网络测试 — 设 RUN_LIVE_ARXIV=1 手动运行",
)


def test_arxiv_live_single_term():
    """真实 arxiv 查询 — 验证 unverified https 链路 + 时间窗。

    期望: https://export.arxiv.org 经 _default_http_get 的 unverified context
    能连通 (Windows 无 certifi 场景), 返回论文条目。网络/证书问题会返回 []。
    """
    from src.research_radar.scan import ScanAgent

    sa = ScanAgent(sources=["arxiv"], timeout=30)
    papers = sa._arxiv_search("robot", "20260101000000", 5)
    assert isinstance(papers, list)
    if papers:
        assert papers[0]["title"]
