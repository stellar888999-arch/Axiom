"""P1 (2026-08-14): usage 四桶统计测试 — normalize/record/snapshot/落盘。"""
from __future__ import annotations

import json

import pytest


@pytest.fixture(autouse=True)
def _reset_stats(monkeypatch):
    """每个测试独立 — 模块级 _stats 会被其他测试的 service.complete 调用污染。"""
    from src.deepseek import usage_stats
    usage_stats.reset()
    yield


class TestNormalizeUsage:
    def test_top_level_cache_hit(self):
        from src.deepseek.usage_stats import normalize_usage
        u = {"prompt_tokens": 1000, "completion_tokens": 50,
             "prompt_cache_hit_tokens": 900, "prompt_cache_miss_tokens": 100}
        b = normalize_usage(u)
        assert b == {"uncached": 100, "cache_read": 900, "output": 50, "input": 1000}

    def test_nested_cached_tokens(self):
        """OpenAI 风格嵌套 prompt_tokens_details.cached_tokens。"""
        from src.deepseek.usage_stats import normalize_usage
        u = {"prompt_tokens": 800, "completion_tokens": 20,
             "prompt_tokens_details": {"cached_tokens": 700}}
        b = normalize_usage(u)
        assert b["cache_read"] == 700
        assert b["uncached"] == 100

    def test_no_cache_fields_all_uncached(self):
        from src.deepseek.usage_stats import normalize_usage
        u = {"prompt_tokens": 500, "completion_tokens": 10}
        b = normalize_usage(u)
        assert b["cache_read"] == 0
        assert b["uncached"] == 500

    def test_empty_and_none(self):
        from src.deepseek.usage_stats import normalize_usage
        assert normalize_usage(None)["uncached"] == 0
        assert normalize_usage({})["input"] == 0


class TestRecordSnapshot:
    def test_record_accumulates_and_persists(self, tmp_path, monkeypatch):
        from src.deepseek import usage_stats
        monkeypatch.setattr(usage_stats, "_STATE_DIR", tmp_path)
        usage_stats.load()  # 空目录 → 重置
        usage_stats.record({"prompt_tokens": 1000, "completion_tokens": 50,
                            "prompt_cache_hit_tokens": 900,
                            "prompt_cache_miss_tokens": 100})
        usage_stats.record({"prompt_tokens": 500, "completion_tokens": 10})
        s = usage_stats.snapshot()
        assert s["calls"] == 2
        assert s["cache_read_tokens"] == 900
        assert s["uncached_tokens"] == 600
        assert s["output_tokens"] == 60
        assert s["input_tokens"] == 1500
        assert s["cache_hit_rate"] == pytest.approx(900 / 1500, abs=1e-4)
        # 落盘存在且合法
        p = tmp_path / "usage_stats.json"
        assert p.exists()
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["calls"] == 2

    def test_load_restores_history(self, tmp_path, monkeypatch):
        from src.deepseek import usage_stats
        monkeypatch.setattr(usage_stats, "_STATE_DIR", tmp_path)
        (tmp_path / "usage_stats.json").write_text(
            json.dumps({"calls": 9, "uncached_tokens": 100, "cache_read_tokens": 800,
                        "output_tokens": 30, "input_tokens": 900}),
            encoding="utf-8")
        usage_stats.load()
        s = usage_stats.snapshot()
        assert s["calls"] == 9
        assert s["cache_hit_rate"] == pytest.approx(800 / 900, abs=1e-4)


class TestLongTermStats:
    """2026-08-15: 按天聚合 + 最近调用窗口 (锚定落地后命中率趋势可观测)。"""

    def test_daily_aggregation(self, tmp_path, monkeypatch):
        from src.deepseek import usage_stats
        monkeypatch.setattr(usage_stats, "_STATE_DIR", tmp_path)
        usage_stats.load()
        usage_stats.record({"prompt_tokens": 1000, "completion_tokens": 50,
                            "prompt_cache_hit_tokens": 900,
                            "prompt_cache_miss_tokens": 100})
        s = usage_stats.snapshot()
        assert len(s["daily"]) == 1
        d = s["daily"][0]
        assert d["calls"] == 1
        assert d["uncached"] == 100
        assert d["cache_read"] == 900
        assert d["hit_rate"] == pytest.approx(0.9, abs=1e-4)

    def test_recent_window_and_stats(self, tmp_path, monkeypatch):
        from src.deepseek import usage_stats
        monkeypatch.setattr(usage_stats, "_STATE_DIR", tmp_path)
        usage_stats.load()
        # 2 次命中 + 1 次全 miss (模拟锚定切换尖峰)
        usage_stats.record({"prompt_tokens": 1000, "completion_tokens": 50,
                            "prompt_cache_hit_tokens": 950,
                            "prompt_cache_miss_tokens": 50})
        usage_stats.record({"prompt_tokens": 800, "completion_tokens": 30,
                            "prompt_cache_hit_tokens": 780,
                            "prompt_cache_miss_tokens": 20})
        usage_stats.record({"prompt_tokens": 2000, "completion_tokens": 60})
        s = usage_stats.snapshot()
        rs = s["recent_stats"]
        assert rs["window"] == 3
        assert rs["miss_calls"] == 3            # 每次调用都有 uncached>0
        assert rs["max_single_miss"] == 2000   # 尖峰可见
        assert rs["hit_rate"] == pytest.approx(
            (950 + 780) / (1000 + 800 + 2000), abs=1e-4)

    def test_recent_window_capped(self, tmp_path, monkeypatch):
        from src.deepseek import usage_stats
        monkeypatch.setattr(usage_stats, "_STATE_DIR", tmp_path)
        usage_stats.load()
        for i in range(usage_stats.RECENT_MAX + 50):
            usage_stats.record({"prompt_tokens": 100, "completion_tokens": 5,
                                "prompt_cache_hit_tokens": 90,
                                "prompt_cache_miss_tokens": 10})
        s = usage_stats.snapshot()
        assert len(s["recent_stats"]["window"]) if False else True
        assert s["recent_stats"]["window"] == usage_stats.RECENT_MAX

    def test_old_format_file_gets_default_keys(self, tmp_path, monkeypatch):
        """旧版 usage_stats.json (无 days/recent) → load 后补默认键不崩。"""
        from src.deepseek import usage_stats
        monkeypatch.setattr(usage_stats, "_STATE_DIR", tmp_path)
        (tmp_path / "usage_stats.json").write_text(
            json.dumps({"calls": 3, "uncached_tokens": 30, "cache_read_tokens": 270,
                        "output_tokens": 10, "input_tokens": 300}),
            encoding="utf-8")
        usage_stats.load()
        s = usage_stats.snapshot()
        assert s["calls"] == 3
        assert s["daily"] == []
        assert s["cache_hit_rate"] == pytest.approx(270 / 300, abs=1e-4)
