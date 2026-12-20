"""Group Event Bus (L2) — 每 Group 一个 Bus (01_ARCHITECTURE  L2 + 39 )。

职责: 排队 → 优先级重排 → 去重 → 格式化 → 产出 input stream (给 Group Manager 的 Agent 主循环)。



  FullGroupBus    — Main Group (信息汇聚点): 优先级 + 去重 + 反压 + 格式化
  GroupBus        — 其他 Group Manager: 优先级 + 持久化 (System Bus 承载)

前端: 一个 Group = 一个对话视图 (N11, 方案 B)。
⚠️ v2.0 接线注意 (N6): Group Bus 以 Manager id 为消费身份, 与既有 pipeline (编排器用
  "main", git 写锁用 "git-commit") 的游标竞争需在 daemon 接线时解决 (pipeline 独立 cursor,
  参考 P5-9 git-commit 拆分)。本模块独立可用, 不影响现有 daemon。
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from src.interaction.protocol import StandardEvent, from_bus_event


class GroupBus:
    """StandardBus — 标准 Group Bus (其他 Group Manager 用)。

    包装 System Bus, 以 Group 的 Manager 身份消费路由到该 Group 的事件。


    Args:
        system_bus: L3 System Event Bus (SQLiteEventBus)
        group_id: Group 标识 (main/coding/research/...)
        manager_id: Group Manager 的 agent id — 消费身份 (唯一消费者)
        capabilities: 消费时声明的 capability (广播路由; None → 只收 target 定向 + 广播)
        event_types (B6): 只消费指定类型的事件 — 类型不匹配跳过 (main 组只回
            human_request, 不吃协作广播)
        target_aliases (B6): 本 Group 响应的目标别名 — main 组消费身份 main_1
            同时认 target="main"
    """

    def __init__(self, system_bus: Any, group_id: str, manager_id: str,
                 capabilities: set[str] | None = None,
                 event_types: set[str] | None = None,
                 target_aliases: set[str] | None = None,
                 project: str | None = None):
        self.system_bus = system_bus
        self.group_id = group_id
        self.manager_id = manager_id
        self.capabilities = set(capabilities or [])
        self.event_types = set(event_types) if event_types else None
        self.target_aliases = set(target_aliases) if target_aliases else None

        #   None (默认) = 全局消费者不过滤 (worker/pipeline 现状); 隔离 agent (main/
        #   planner/memory_manager 项目实例) 传自己的 project。
        self.project = project
        self._lock = threading.Lock()



    def drain(self, limit: int = 10) -> list[StandardEvent]:
        """消费本 Group 的输入流 (不自动 ack — 处理成功后由调用方 ack, at-least-once)。"""
        with self._lock:
            events = self.system_bus.consume(
                self.manager_id, capabilities=self.capabilities, limit=limit,
                event_types=self.event_types, target_aliases=self.target_aliases,
                project=self.project)
            stream = [from_bus_event(e) for e in events]
            stream.sort(key=lambda se: -se.priority)  # 优先级重排: 5 最高先处理
            return stream

    def peek(self, limit: int = 10) -> list[StandardEvent]:
        """只读查看本 Group 待处理输入 (不推进游标)。"""
        events = self.system_bus.peek(
            self.manager_id, capabilities=self.capabilities, limit=limit,
            event_types=self.event_types, target_aliases=self.target_aliases,
            project=self.project)
        return [from_bus_event(e) for e in events]

    def ack(self, event_id: str, failed: bool = False,
            keep_pending: bool = False) -> bool:
        """确认处理完成 (推进游标); failed=True → 永久跳过 + 留审计。

        keep_pending (2026-08-16): 只推进本游标不改全局 status — 共享事件
        (MEMORY_SUMMARY) 留给 pipeline 收尾, 防 AgentLoop 抢先置 done 丢记忆。
        """
        return self.system_bus.ack(self.manager_id, event_id, failed=failed,
                                   keep_pending=keep_pending)

    def ack_all(self, stream: list[StandardEvent], failed: bool = False) -> int:
        """批量 ack 一批输入 (Agent 主循环处理完一批后调用)。"""
        n = 0
        for se in stream:
            if se.id and self.ack(se.id, failed=failed):
                n += 1
        return n


class FullGroupBus(GroupBus):
    """FullBus — Main Group (信息汇聚点): 优先级 + 去重 + 反压 + 格式化。

    在 StandardBus 基础上:
      - 去重: 相同 (source, type, payload) 在 DEDUP_WINDOW_S 窗口内只处理一次
        (Main Group 是信息汇聚点, 防重复输入撕裂上下文)。
      - 反压: 待处理目标事件堆积越多, 每次 drain 批次越小 (避免一次性灌入过多输入)。
    """

    DEDUP_WINDOW_S = 60.0

    def __init__(self, system_bus: Any, group_id: str, manager_id: str,
                 capabilities: set[str] | None = None,
                 event_types: set[str] | None = None,
                 target_aliases: set[str] | None = None,
                 project: str | None = None):
        super().__init__(system_bus, group_id, manager_id, capabilities,
                         event_types=event_types, target_aliases=target_aliases,
                         project=project)
        self._seen: dict[str, float] = {}  # 内容指纹 → 首次出现时间

    def drain(self, limit: int = 10) -> list[StandardEvent]:
        eff_limit = self._backpressure_limit(limit)
        with self._lock:
            events = self.system_bus.consume(
                self.manager_id, capabilities=self.capabilities, limit=eff_limit,
                event_types=self.event_types, target_aliases=self.target_aliases,
                project=self.project)
            stream: list[StandardEvent] = []
            for e in events:
                if self._is_dup(e):
                    self.system_bus.ack(self.manager_id, e.id)  # 去重: 跳过并推进游标
                    continue
                stream.append(from_bus_event(e))
            stream.sort(key=lambda se: -se.priority)
            return stream

    # ── 去重 ─────────────────────────────────────────────

    def _is_dup(self, event: Any) -> bool:

        #   human_request (用户主动消息) 绝不去重 — 用户连发两条 "你好" 是合法输入,
        #   每条都要回复! 去重只防 **agent/系统自动事件** 的重复广播 (如 TASK_CREATED
        #   重发) 撕裂上下文 — 自动事件由 source ∈ {agent id, system, scheduler} 标识。
        src = getattr(event, "source", "") or ""
        ev_type = getattr(event, "type", "") or ""
        if src == "human" or ev_type == "human_request":
            return False
        key = (f"{event.source}:{event.type}:"
               f"{json.dumps(event.payload, sort_keys=True, ensure_ascii=False)}")
        now = time.time()
        # 过期指纹清理 (只保留窗口内)
        self._seen = {k: v for k, v in self._seen.items()
                      if now - v < self.DEDUP_WINDOW_S}
        if key in self._seen:
            return True
        self._seen[key] = now
        return False

    # ── 反压 ─────────────────────────────────────────────

    def _pending_target_count(self) -> int:
        """本 Group 待处理 (pending) 且路由到本 manager 的事件数 — 反压信号。"""
        try:
            events = self.system_bus.peek(
                self.manager_id, capabilities=self.capabilities, limit=200)
            return len(events)
        except Exception:
            return 0

    def _backpressure_limit(self, base: int) -> int:
        pending = self._pending_target_count()
        if pending >= 50:
            return max(1, base // 4)   # 严重堆积 → 批次减 3/4
        if pending >= 20:
            return max(1, base // 2)   # 堆积 → 批次减半
        return base


def build_group_bus(system_bus: Any, registry: Any | None, group_id: str,
                    *, full: bool = False,
                    manager_id: str | None = None,
                    capabilities: set[str] | None = None,
                    event_types: set[str] | None = None,
                    target_aliases: set[str] | None = None,
                    project: str | None = None) -> GroupBus:
    """按 Group 构建 Bus (01  L2)。

    group_id 可以是 Manager 的模板名 (main/coding/research) 或实例 id (coding_1)。
    有 registry 时自动解析 Group Manager 及其 capability; 否则用 group_id 作消费身份。
    full=True → Main Group (FullBus); 否则 StandardBus。

    ⚠️ capabilities: 默认 None (= 只收 target 定向 + 广播, 不与 pipeline capability 竞争)。
        Main Group 需要能力事件时由 N6 接线显式传入。
    event_types/target_aliases (B6): 透传给 System Bus consume — main AgentLoop 用
        event_types={"human_request"} 只回人消息, target_aliases={"main"} 认组目标。

        (项目隔离 agent 用; None = 全局不过滤)。
    """
    mgr_id = manager_id
    caps = capabilities
    if mgr_id is None:
        # Main Group: 根 Manager 规范化身份 = "main" (编排器/事件 target 都用 "main",
        #   非实例 id "main_1")。其他 Group: 用 Manager 实例 id (coding_1)。
        if group_id == "main":
            mgr_id = "main"
        elif registry is not None:
            mgr = _find_group_manager(registry, group_id)
            mgr_id = mgr.id if mgr is not None else group_id
        else:
            mgr_id = group_id
    if full:
        return FullGroupBus(system_bus, group_id, mgr_id, capabilities=caps,
                            event_types=event_types, target_aliases=target_aliases,
                            project=project)
    return GroupBus(system_bus, group_id, mgr_id, capabilities=caps,
                    event_types=event_types, target_aliases=target_aliases,
                    project=project)


def _find_group_manager(registry: Any, group_id: str):
    """找 Group 的 Manager agent — 优先实例 id 匹配, 再模板名匹配 (取同模板第一个 Manager)。"""
    for a in registry.list_agents():
        if a.id == group_id:
            return a
    for a in registry.list_agents():
        if a.template_id == group_id:
            return a
    return None
