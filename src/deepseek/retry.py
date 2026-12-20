"""P2 (2026-08-14, harness `llm-retry`/`retry-policy.ts` 移植): 指数退避重试规范化。

曾两处手写退避 (api_adapter chat/chat_stream): 429 用 min(2×2^n, 15s)、5xx 用
min(1×2^n, 8s) — 无 jitter (雷暴式同步重试), 不尊重服务端 Retry-After。
统一: 500ms 起 ×2 上限 10s ±10% jitter; Retry-After 头优先 (上限放宽防无限等);
只重试瞬时码 (429 + 5xx)。
"""

from __future__ import annotations

import logging
import random

logger = logging.getLogger(__name__)

# 可重试状态码 (harness retry-policy: RATE_LIMIT + SERVER 类瞬态)
RETRYABLE_CODES = {429, 500, 502, 503, 504}

INITIAL_DELAY = 0.5      # 500ms 起
MAX_DELAY = 10.0         # 上限 10s
JITTER = 0.1             # ±10%


def is_retryable(status_code: int) -> bool:
    """是否可重试 — 只针对瞬时码 (4xx 业务错误直接失败)。"""
    return status_code in RETRYABLE_CODES


def parse_retry_after(headers: object | None) -> float | None:
    """解析 HTTP Retry-After 头 (秒; 支持 date 格式时返回 None 走默认退避)。"""
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is None:
            return None
        return max(float(str(raw).strip()), 0.1)
    except Exception:
        return None


def backoff_delay(attempt: int, retry_after: float | None = None,
                  initial: float = INITIAL_DELAY,
                  max_delay: float = MAX_DELAY,
                  jitter: float = JITTER) -> float:
    """指数退避: initial × 2^attempt, 上限 max_delay, ±jitter 抖动。

    retry_after: 服务端显式退避指令 → 优先 (上限放宽 4× 防无限等, harness
    `providerRetryAfterMs` 语义)。
    """
    if retry_after is not None and retry_after > 0:
        return min(retry_after, max_delay * 4)
    delay = min(initial * (2 ** max(attempt, 0)), max_delay)
    if jitter > 0:
        delay = delay * (1 + random.uniform(-jitter, jitter))
    return max(delay, 0.1)


def sleep_backoff(attempt: int, retry_after: float | None = None,
                  initial: float = INITIAL_DELAY,
                  max_delay: float = MAX_DELAY,
                  jitter: float = JITTER) -> float:
    """退避并 sleep — 返回实际等待秒数 (日志用)。"""
    import time
    delay = backoff_delay(attempt, retry_after, initial, max_delay, jitter)
    time.sleep(delay)
    return delay
