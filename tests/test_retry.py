"""P2 (2026-08-14): 指数退避重试规范化测试 — 退避公式/上限/抖动/Retry-After/可重试码。"""
from __future__ import annotations

import pytest


class TestBackoffDelay:
    def test_exponential_growth(self):
        from src.deepseek.retry import backoff_delay
        d0 = backoff_delay(0, jitter=0)
        d1 = backoff_delay(1, jitter=0)
        d2 = backoff_delay(2, jitter=0)
        assert d0 == pytest.approx(0.5)
        assert d1 == pytest.approx(1.0)
        assert d2 == pytest.approx(2.0)

    def test_capped_at_max(self):
        from src.deepseek.retry import backoff_delay
        for attempt in (5, 10, 20):
            assert backoff_delay(attempt, jitter=0) == pytest.approx(10.0)

    def test_jitter_within_range(self):
        from src.deepseek.retry import backoff_delay
        for _ in range(50):
            d = backoff_delay(2, jitter=0.1)  # 基础 2.0
            assert 1.8 <= d <= 2.2

    def test_retry_after_priority(self):
        """服务端 Retry-After 优先 (上限放宽 4×)。"""
        from src.deepseek.retry import backoff_delay
        assert backoff_delay(0, retry_after=3.0) == pytest.approx(3.0)
        # 超大 retry-after 也封顶 (40s) 防无限等
        assert backoff_delay(0, retry_after=300.0) == pytest.approx(40.0)

    def test_minimum_delay(self):
        from src.deepseek.retry import backoff_delay
        assert backoff_delay(0, jitter=0.15) >= 0.1


class TestIsRetryable:
    def test_codes(self):
        from src.deepseek.retry import is_retryable
        for code in (429, 500, 502, 503, 504):
            assert is_retryable(code)
        for code in (400, 401, 403, 404, 422):
            assert not is_retryable(code)


class TestParseRetryAfter:
    def test_seconds_header(self):
        from src.deepseek.retry import parse_retry_after

        class _H:
            def get(self, k):
                return "2.5" if k in ("Retry-After", "retry-after") else None
        assert parse_retry_after(_H()) == pytest.approx(2.5)

    def test_missing_or_bad(self):
        from src.deepseek.retry import parse_retry_after

        class _NoneH:
            def get(self, k):
                return None
        assert parse_retry_after(_NoneH()) is None
        assert parse_retry_after(None) is None

        class _BadH:
            def get(self, k):
                return "not-a-number"
        assert parse_retry_after(_BadH()) is None
