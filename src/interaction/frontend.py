"""Interaction Layer 前端通信 (01_ARCHITECTURE ) — Event Stream 推送。

Interaction Layer ──SSE/WebSocket──→ 前端 Event Stream 渲染层:
  - 推送 StandardEvent (按 type 渲染: 气泡/任务卡片/汇报卡片/通知条/执行卡)
  - Group 视图: 一个 Group = 一个对话列
  - 不复用 SessionPage / WorkspaceChat (v2.0 弃用 OpenCode 会话层)

实现 (方案 A, N11 前端适配前的桥):
  EventStreamHub  — 内存订阅者 + fan-out push (SSE/WS 端点接入点, N11 接线)
  SessionFrontend — 方案 A 适配器占位: 往 OpenCode session 写消息 (旧路径, 仅文档)
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from .protocol import StandardEvent

logger = logging.getLogger(__name__)

Subscriber = Callable[[StandardEvent], None]


class EventStreamHub:
    """Event Stream 推送中枢 — 订阅者注册 + fan-out。

    N11 (前端自研 Event Stream 渲染) 接入: SSE/WebSocket 端点把连接注册为订阅者,
    push() 把 StandardEvent 广播给所有订阅者。线程安全。
    """

    def __init__(self) -> None:
        self._subscribers: list[Subscriber] = []
        self._lock = threading.Lock()

    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        """注册订阅者, 返回取消订阅函数。"""
        with self._lock:
            self._subscribers.append(subscriber)
        return lambda: self.unsubscribe(subscriber)

    def unsubscribe(self, subscriber: Subscriber) -> None:
        with self._lock:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

    def push(self, se: StandardEvent) -> None:
        """广播一个 StandardEvent 给所有订阅者 (单订阅者异常不拖垮其余)。"""
        with self._lock:
            subs = list(self._subscribers)
        for sub in subs:
            try:
                sub(se)
            except Exception:
                logger.exception("frontend 订阅者处理 StandardEvent 异常")

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._subscribers)


class SessionFrontend:
    """方案 A 适配器 (占位, 01_ARCHITECTURE  frontend.py)。

    旧路径: 往 OpenCode session 写消息。v2.0 弃用 OpenCode 会话层, 本类仅保留接口文档
    —— N11 用 EventStreamHub + SSE 取代。若仍需往旧 session 写, 在此实现 write_message。
    """

    def push(self, se: StandardEvent) -> None:
        raise NotImplementedError(
            "SessionFrontend 是旧方案 A 占位 — v2.0 用 EventStreamHub + SSE (N11)。")
