"""



  publish(event) / consume(cursor) / ack(cursor) 三操作不变，
  换实现不改业务代码。
    - 实现 A: SQLiteEventBus  —— V0.2-V0.4 生产实现（事务写锁）
    - 实现 B: RedisStreamsBus —— 跨机时加一个实现（consumer group 替代游标）
  切换: config/eventbus.yaml 一行配置。


  每个消费者一张游标 (consumer_id, last_read_id)。
  消费 = 读 id > last_read_id 的可见事件 → 处理 → ack 推进游标。
  非本消费者的路由事件（target/capability 不匹配）被跳过并永久推进游标。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .types import Event


class IEventBus(ABC):
    """事件总线接口 — 任何实现都必须满足这三个操作 + 游标查询。"""

    @abstractmethod
    def publish(self, event: Event) -> Event:
        """发布事件（分配 id + 入库）。返回带 id 的完整事件。"""

    @abstractmethod
    def consume(self, consumer_id: str, capabilities: set[str] | None = None,
                limit: int = 10) -> list[Event]:
        """消费本消费者可见的事件（id > 游标, 路由匹配, wake_at 到点）。

        返回待处理事件，不推进游标（at-least-once: 崩溃后未 ack 的事件会重投）。
        非本消费者的路由事件在扫描时跳过并推进游标（永久跳过）。
        """

    @abstractmethod
    def ack(self, consumer_id: str, event_id: str, failed: bool = False) -> bool:
        """确认处理完成: 推进游标到 event_id，status 置 done（或 failed）。

        failed=True 表示该事件无法处理（如 payload 非法），永久跳过 + 留审计。
        """

    @abstractmethod
    def peek(self, consumer_id: str, capabilities: set[str] | None = None,
             limit: int = 10) -> list[Event]:
        """只读查看本消费者可见的事件 — 不推进游标、不消费。

        用于: 恢复协议检查待投递事件（如 WAKE）、前端面板巡检。
        """

    @abstractmethod
    def get_cursor(self, consumer_id: str) -> int:
        """读取消费者当前游标（last_read_id）。"""

    @abstractmethod
    def stats(self) -> dict:
        """总线统计（总事件数/各状态分布），供监控/测试。"""
