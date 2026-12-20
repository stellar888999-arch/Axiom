"""P1 (2026-08-14): spill 外置测试 — 超长输出外置/预览/降级/可读性。"""
from __future__ import annotations

from pathlib import Path

import pytest


def _tool_result(output, success=True, error=""):
    class _TR:
        def __init__(self):
            self.success = success
            self.output = output
            self.error = error
    return _TR()


class TestMaybeSpill:
    def test_small_text_unchanged(self):
        from src.tools.spill import maybe_spill
        assert maybe_spill("short") == "short"
        assert maybe_spill("") == ""

    def test_large_text_spilled_with_locator(self, monkeypatch, tmp_path):
        from src.tools import spill
        monkeypatch.setattr(spill, "spill_root", lambda: tmp_path)
        big = "A" * 100 + ("内容" * 20000)  # > 16KB UTF-8
        out = spill.maybe_spill(big)
        assert "[工具输出外置" in out
        assert "file_read" in out
        # 定位符路径真实存在且内容完整
        start = out.index("state_spills") if "state_spills" in out else out.index("spill_")
        # 提取路径: 从 "[工具输出外置: 全文 X 字节已存 " 之后到 " — " 之前
        path_part = out.split("已存 ", 1)[1].split(" — ", 1)[0]
        p = Path(path_part)
        assert p.exists()
        assert p.read_text(encoding="utf-8") == big
        # 预览含头尾
        assert out.endswith(big[-2000:])

    def test_failure_degrades_to_original(self, monkeypatch):
        from src.tools import spill

        def _boom():
            raise OSError("disk full")
        monkeypatch.setattr(spill, "spill_root", _boom)
        big = "X" * 30000
        assert spill.maybe_spill(big) == big  # 降级: 外置失败保留原文

    def test_read_back_returns_full_text_no_recycle(self, monkeypatch, tmp_path):
        """ 防 read→spill→read 死循环 (DSH L196): 读回 spill 文件内容 →

        digest 命中 → 直接给全文, 不再二次外置。"""
        from src.tools import spill
        monkeypatch.setattr(spill, "spill_root", lambda: tmp_path)
        spill._KNOWN_SPILLS.clear()
        big = "Q" * 20000
        out1 = spill.maybe_spill(big)
        assert "[工具输出外置" in out1  # 首次外置
        path_part = out1.split("已存 ", 1)[1].split(" — ", 1)[0]
        # LLM 读回 spill 文件 → 内容 = big → 再调 maybe_spill
        read_back = Path(path_part).read_text(encoding="utf-8")
        out2 = spill.maybe_spill(read_back)
        assert out2 == read_back, "读回内容不得再次外置 (死循环!)"
        # 且没有产生第二个 spill 文件
        files = list(tmp_path.glob("spill_*.txt"))
        assert len(files) == 1
        spill._KNOWN_SPILLS.clear()

    def test_spill_file_readable_by_file_read_tool(self, tmp_path, monkeypatch):
        """P0 黑名单联动: spill 文件路径不得命中敏感黑名单 (file_read 必须能读)。"""
        from src.tools import spill
        from src.tools.base import is_sensitive_path
        monkeypatch.setattr(spill, "spill_root", lambda: tmp_path)
        big = "Y" * 20000
        out = spill.maybe_spill(big)
        path_part = out.split("已存 ", 1)[1].split(" — ", 1)[0]
        assert not is_sensitive_path(path_part), "spill 路径被敏感黑名单拦截, file_read 读不到!"


class TestToolResultText:
    def test_small_result_unchanged(self):
        from src.interaction.loop import InteractionLoop
        assert InteractionLoop._tool_result_text(_tool_result("hello")) == "hello"

    def test_medium_result_truncated_head_tail(self):
        """4000-16000 之间: 保持原截断 (省 token)。"""
        from src.interaction.loop import InteractionLoop
        text = "M" * 5000
        out = InteractionLoop._tool_result_text(_tool_result(text))
        assert "输出截断" in out
        assert out.startswith("M")
        assert out.endswith("M")

    def test_huge_result_spilled(self, monkeypatch, tmp_path):
        """>16KB: 外置 + 预览定位符 (不再硬截断)。"""
        from src.interaction.loop import InteractionLoop
        from src.tools import spill
        monkeypatch.setattr(spill, "spill_root", lambda: tmp_path)
        big = "Z" * 30000
        out = InteractionLoop._tool_result_text(_tool_result(big))
        assert "[工具输出外置" in out
        assert "输出截断" not in out

    def test_error_result_unchanged(self):
        from src.interaction.loop import InteractionLoop
        out = InteractionLoop._tool_result_text(_tool_result(None, success=False, error="boom"))
        assert out.startswith("ERROR:")
