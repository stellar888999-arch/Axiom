"""



  - 两层类型系统: StandardEvent (L4 通信协议, 7 类) 外层信封 + 29 域事件 (L3 业务域, 20 个) 内层事实。
    System Bus 只看信封字段 (target/priority/source) 路由，不解析 payload.event_type。
  - 持久化合并行: 信封字段 + 域事件字段 (protocol_type/reply_to 列 + type/payload)。
  - 跨 Group 控制校验兜底: 控制事件 target 是 Group Worker 且 source ≠ worker.manager_id → 拒绝投递
    (41 §L3 第二道强制，Interaction Layer 是第一道)。


选 SQLite 的理由:
  - Memory Manager 的"写锁"要事务 — SQLite 原子写入直接保证（文件队列做不到）
  - 前端 Message Bus 面板可直接 SELECT 查询，不用后端转一层
  - sqlite3 是 Python 内置，零依赖


消费可靠性: at-least-once。consume 不推进游标；处理成功后 ack 才推进。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time

logger = logging.getLogger(__name__)
from datetime import datetime
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

from .interface import IEventBus
from .types import EVENT_REGISTRY, Event
from .types import make_event



# 信息事件 (report/read: TASK_PHASE_COMPLETE/AGENT_FAILED/REVIEW_RESULT/GIT_COMMIT_DONE 等) 不限制。
CONTROL_EVENT_TYPES: frozenset[str] = frozenset({
    "TASK_CREATED", "TASK_ESCALATED", "COLLAB_STARTED", "REVIEW_REQUEST",
    "GIT_COMMIT_REQUEST", "TASK_CONFIRMED", "WAKE",
})


def _public_id(seq: int) -> str:
    """SQLite rowid → 信封 id (evt_0042)。"""
    return f"evt_{seq:04d}"


def _parse_seq(public_id: str) -> int | None:
    """信封 id → rowid。非法返回 None。"""
    if not public_id.startswith("evt_"):
        return None
    try:
        return int(public_id[4:])
    except ValueError:
        return None


class SQLiteEventBus(IEventBus):
    """基于 SQLite 的事件总线实现 (L3 System Bus)。

    Args:
        db_path: SQLite 文件路径（默认 state/event_bus.db）
        agent_resolver: 可选 callable(agent_id) -> 带 manager_id/template_id 的对象或 None。
            提供时启用跨 Group 控制校验兜底 (41 §L3) — 控制事件 target 是 Worker 且
            source ≠ worker.manager_id → 拒绝投递。daemon/api_server 接线时注入 registry。
    """

    def __init__(self, db_path: str | Path = "state/event_bus.db",
                 agent_resolver: Callable[[str], Any] | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # 串行化 publish/ack 事务（线程安全）
        self._agent_resolver = agent_resolver

        #   _connect 只在本线程首次调用时建连, 线程退出随 GC 关闭。
        self._local = threading.local()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """每线程复用一条连接 —  2026-08-13 审计 P1: 曾每操作新建连接 + 每次
        跑 PRAGMA journal_mode=WAL → 空闲 daemon 每秒 5-6 次连接开合 (实测
        ~2.1% 空闲 CPU 的主要来源)。现 threading.local 每线程一条长连接,
        WAL/foreign_keys 只在建连时设一次; `with` 语句仍负责 commit/rollback
        (sqlite3 连接上下文管理器: 正常退出 commit, 异常回滚)。"""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    target TEXT,
                    capability TEXT,
                    priority INTEGER NOT NULL DEFAULT 3,
                    payload TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    wake_at TEXT,
                    wait_event TEXT,
                    protocol_type TEXT,
                    reply_to TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consumer_cursors (
                    consumer_id TEXT PRIMARY KEY,
                    last_read_id INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # P5-22 (2026-08-05): 加 last_seen 心跳列 — 清理死游标 (consumer_cursors 行从不删除,
            #   已停机消费者永久占行 → sweep_orphans 误判其 target 有消费者永不清理)
            try:
                conn.execute(
                    "ALTER TABLE consumer_cursors ADD COLUMN last_seen INTEGER NOT NULL DEFAULT 0")
                conn.commit()
            except sqlite3.OperationalError:
                pass  # 列已存在（非首次启动）
            # N2 (2026-08-05): v2.0 两层类型系统 — events 加 protocol_type/reply_to 列

            try:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN protocol_type TEXT")
                conn.execute(
                    "ALTER TABLE events ADD COLUMN reply_to TEXT")
                conn.commit()
            except sqlite3.OperationalError:
                pass  # 列已存在（非首次启动）

            try:
                conn.execute("ALTER TABLE events ADD COLUMN project TEXT NOT NULL DEFAULT ''")
                conn.commit()
            except sqlite3.OperationalError:
                pass  # 列已存在

            #   曾只有主键索引 → 保留窗口内的 done 行全部扫过。加 (status, id) 复合索引
            #   让 pending 行直接命中 (project 过滤场景少, 保守只建主查询索引, 避免写放大)。
            try:
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_status_id "
                    "ON events(status, id)")
                conn.commit()
            except sqlite3.OperationalError:
                pass

    # ── IEventBus 实现 ────────────────────────────────────

    def publish(self, event: Event) -> Event:
        from .types import validate_event

        validate_event(event)  # 不符合 29 注册表 → 拒绝入库
        self._enforce_cross_group(event)  # 41 §L3: 跨 Group 控制校验兜底
        return self._insert(event)

    def publish_standard(self, se: Any) -> Event:
        """发布 StandardEvent (L4 通信协议, 29 v0.4 )。

        StandardEvent → 域事件 (to_bus_event): protocol_type 持久化 + type=域事件类型
        (或协议类型本身, 当无域事件如 human_request)。协议类型事件跳过域注册表校验。

        P0 (2026-08-07): agent_delta 是瞬时流数据 (仅 SSE 推流用) → 直接写入 done,
        不阻塞任何消费者游标 (曾 8000+ pending delta 堆积 → main_1 cursor scan 极慢)。
        """
        from src.interaction.protocol import to_bus_event

        evt = to_bus_event(se)
        # agent_delta / agent_report / tool_start / tool_result → display-only, 不进入消费队列

        #  子 agent event_types 含 tool_result + 广播 target=None → 所有子 agent 消费
        #  别人的 tool_result 当新输入喂 LLM → 无限循环输出 (用户反馈"子agent一直在输出")。
        #  工具结果已在 InteractionLoop 内部喂给执行 agent, bus 层仅前端显示用。)
        if evt.type in ("assistant_delta", "assistant_text", "tool_start", "tool_result"):
            setattr(evt, '_status_override', 'done')
        if evt.type in EVENT_REGISTRY:
            from .types import validate_event

            validate_event(evt)  # 域事件 → 按 29 注册表校验
        else:
            # 协议类型事件 (human_request 等无域事件) — 校验信封基本字段
            if not evt.source:
                from .types import EventValidationError

                raise EventValidationError("信封缺少 source (谁发的)。")
            if not (1 <= evt.priority <= 5):
                from .types import EventValidationError

                raise EventValidationError(
                    f"priority 必须在 1-5，收到 {evt.priority!r}。")
        self._enforce_cross_group(evt)
        return self._insert(evt)

    def _insert(self, event: Event) -> Event:
        """写库 + 分配 id (publish/publish_standard 共用)。

        P0 (2026-08-07): agent_delta 瞬时流数据直接写 done, 不阻塞消费者游标。
        """
        status = getattr(event, '_status_override', 'pending')
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (type, source, target, capability, priority,
                                    payload, ts, status, wake_at, wait_event,
                                    protocol_type, reply_to, project)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.type,
                    event.source,
                    event.target,
                    event.capability,
                    event.priority,
                    json.dumps(event.payload, ensure_ascii=False),
                    event.ts,
                    status,
                    event.wake_at,
                    event.wait_event,
                    event.protocol_type,
                    event.reply_to,
                    getattr(event, "project", "") or "",
                ),
            )
            event.seq = cur.lastrowid
            event.id = _public_id(cur.lastrowid)
            conn.commit()
        return event

    def _enforce_cross_group(self, event: Event) -> None:
        """41 §L3 跨 Group 控制校验兜底 — 控制事件 target 是 Worker 且 source ≠ worker.manager → 拒绝。

        Interaction Layer (executor) 是第一道；本方法在 System Bus 兜底。
        未配置 agent_resolver → 跳过（老部署不启用）。
        """
        if self._agent_resolver is None:
            return
        if not event.target or event.type not in CONTROL_EVENT_TYPES:
            return
        target = self._agent_resolver(event.target)
        if target is None:
            return  # 目标不存在 → 不拦截 (孤儿由 sweep_orphans 处理)
        manager_id = getattr(target, "manager_id", None)
        if not manager_id:
            return
        from .types import EventValidationError

        if event.source == manager_id:
            return  # 直接 manager 指挥自己 worker → 放行
        raise EventValidationError(
            f"跨 Group 控制拒绝 (41 §L3): {event.type} target={event.target} "
            f"是 {getattr(target, 'template_id', '?')} worker, "
            f"source={event.source} ≠ manager={manager_id}。控制事件只准发给 Group Manager。")

    def consume(self, consumer_id: str, capabilities: set[str] | None = None,
                limit: int = 10, event_types: set[str] | None = None,
                target_aliases: set[str] | None = None,
                project: str | None = None) -> list[Event]:
        """返回本消费者可见的事件（pending + 到点 + 路由匹配），并推进游标。


        不阻塞: 未到点的事件不阻挡其后事件的投递。
        不丢失: 游标推进不会跳过未到点的事件（见 ack 的 barrier 逻辑）。
        推进: 路由不匹配的事件被永久跳过（游标越过）；返回的事件需 ack 后才推进。

        event_types (B6): 只消费指定 evt.type 的事件 — 类型不匹配的事件跳过
            （推进游标）。pipeline 用它隔离自己关心的域（如编排器只收协作事件），
            不再被广播/定向的 human_request 卡住游标。
        target_aliases (B6): 本消费者还响应的目标别名 — target 是该别名的事件
            也路由到本消费者（如 main AgentLoop 消费身份 main_1 同时认 target="main"）。

            如 worker/pipeline，兼容现状）; 非 None（含 ""）= 只消费 project 相等的事件
            （项目隔离 agent 只收自己项目 + 全局 main 只收 project='' 的框架级事件）。
        """
        capabilities = capabilities or set()
        with self._lock, self._connect() as conn:
            # 42 P5-2 (2026-08-04): 首次消费即登记游标行（即使无事件可读）—
            #   否则空消费者在 consumer_cursors 无记录, sweep_orphans 会误判其 target
            #   事件为"无消费者"而清扫掉。
            self._ensure_consumer(conn, consumer_id)
            cursor = self._cursor(conn, consumer_id)
            matched, last_skip, _ = self._select_visible(
                conn, consumer_id, capabilities, cursor, limit,
                event_types=event_types, target_aliases=target_aliases,
                project=project)
            if last_skip > cursor:
                self._set_cursor(conn, consumer_id, last_skip)
            conn.commit()
        return matched

    def peek(self, consumer_id: str, capabilities: set[str] | None = None,
             limit: int = 10, event_types: set[str] | None = None,
             target_aliases: set[str] | None = None,
             project: str | None = None) -> list[Event]:
        """只读查看本消费者可见的事件 — 不推进游标、不消费。

        用于: 恢复协议检查待投递事件（如 WAKE）、前端面板巡检。
        """
        capabilities = capabilities or set()
        with self._lock, self._connect() as conn:
            cursor = self._cursor(conn, consumer_id)
            matched, _, _ = self._select_visible(
                conn, consumer_id, capabilities, cursor, limit,
                event_types=event_types, target_aliases=target_aliases,
                project=project)
        return matched

    def list_events(self, after_seq: int = 0, group_members: set[str] | None = None,
                    limit: int = 50,
                    before_seq: int | None = None, order: str = "asc",
                    include_deltas: bool = True,
                    project: str | None = None) -> list[Event]:
        """读取事件流 (N9 + D14) — 按 seq 排序返回，不消费、不推进游标。


            显式 '' → 严格只返回全局事件 (全局视图, 不混项目消息);
            非空 → 只返回该项目事件 (对话按项目过滤)。

        供 /api/v2/events (Group 对话视图) + /api/v2/events/stream (SSE 轮询) 后端。
        group_members: 该 Group 的成员 id 集合 (manager + 直接 workers) —
            返回 target/source ∈ 成员 或广播 (target IS NULL) 的事件；
            不传 → 全部事件。
        before_seq: 可选，只返回 id < before_seq 的事件 (D14: 上滑加载更早消息)。
        order: "asc" (默认，最旧在前) / "desc" (最新在前，配合 before_seq 加载最新 N 条)。
        include_deltas: True → SSE 实时流需要 agent_delta 驱动前端流式渲染；
            False (默认) → 历史查询过滤瞬时 delta 碎片。


           SQL 比较直接用整数。
        """
        with self._connect() as conn:
            after_id = max(0, int(after_seq or 0))
            before_clause = ""
            extra_params: list = []
            if before_seq is not None:
                before_id = int(before_seq)
                before_clause = " AND id < ?"
                extra_params.append(before_id)
            dir_clause = "DESC" if order == "desc" else "ASC"
            # R13 (2026-08-07): agent_delta 是瞬时流数据, 历史查询不应返回 —
            #   但 SSE 实时推流需要 delta 驱动前端流式渲染 (P0: include_deltas=True)。
            delta_filter = "" if include_deltas else " AND (protocol_type IS NULL OR protocol_type != 'agent_delta')"

            #   ('' = 只全局事件, 'P' = 只项目 P) — 全局视图不混项目消息
            project_clause = ""
            if project is not None:
                project_clause = " AND project = ?"
                extra_params.append(project)
            if group_members:
                members = list(group_members)
                ph = ",".join("?" * len(members))
                # N20 (2026-08-07): 曾 `target IS NULL OR target IN (...) OR source IN (...)`
                #   → target IS NULL 无条件放行所有广播事件，导致 main 的 agent_delta
                #   (target=NULL) 泄漏到 coding 组。修复: 广播事件 (target IS NULL)
                #   只在 protocol_type IS NULL (域事件广播, 如 TASK_CREATED) 时跨组可见;
                #   agent_delta/tool_start 等显示事件只在 source ∈ members 时可见。
                rows = conn.execute(
                    f"""
                    SELECT * FROM events
                    WHERE id > ?{before_clause}{delta_filter}{project_clause}
                      AND (
                        target IN ({ph})
                        OR source IN ({ph})
                        OR (target IS NULL AND protocol_type IS NULL)
                      )
                    ORDER BY id {dir_clause}
                    LIMIT ?
                    """,
                    (after_id, *extra_params, *members, *members, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT * FROM events WHERE id > ?{before_clause}{delta_filter}{project_clause} ORDER BY id {dir_clause} LIMIT ?",
                    (after_id, *extra_params, limit),
                ).fetchall()
        result: list[Event] = []
        for r in rows:
            try:
                result.append(self._row_to_event(r))
            except (json.JSONDecodeError, TypeError, KeyError) as e:
                logger.warning("SQLiteEventBus.list_events: 跳过损坏行 %d: %s", r["id"], e)
        return result

    def _select_visible(self, conn, consumer_id: str, capabilities: set[str],
                        cursor: int, limit: int,
                        event_types: set[str] | None = None,
                        target_aliases: set[str] | None = None,
                        project: str | None = None):
        """选取可见事件 + 路由跳过信息（consume/peek 共用）。

        返回 (matched, last_skip, first_gated):
          matched    — 本消费者要处理的事件
          last_skip  — 路由不匹配事件的最后一个 id（游标可推进到此，但不越过 first_gated）
          first_gated — 本批次第一个未到点事件 id（游标 barrier，不得越过）

        跳过语义:
          - event_types 过滤 (B6): 类型不匹配 → 跳过（游标越过, 不属于任何消费者）
          - 无 target 无 capability 的广播 → 路由不匹配时跳过（游标越过）
          - 定向事件 (target 非空) 且本消费者不匹配 → 跳过（游标越过）。每个消费者
            游标独立, 跳过只推进自己的游标, 不隐藏事件 — 目标消费者仍能按自己游标读到。

            不等 → 跳过（游标越过）。项目隔离 agent 按项目分流; 全局 main (project='')
            不抢项目事件, 项目 main 不抢全局/他项目事件。


          瞬时流数据不应阻塞 consumer cursor (曾 8000+ pending delta → O(n) scan → 永久不回复)。
        """
        sql = """
            SELECT * FROM events
            WHERE id > ? AND status = 'pending'
        """
        params: list = [cursor]
        if project is not None:
            sql += " AND project = ?"
            params.append(project)
        sql += " ORDER BY id ASC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()

        matched: list[Event] = []
        last_skip = cursor
        first_gated = None
        for row in rows:
            try:
                evt = self._row_to_event(row)
            except (json.JSONDecodeError, TypeError, KeyError) as e:
                # C1: 单条损坏 payload 不瘫痪全部消费者。
                # 标记 done → 推进游标越过 → 记日志 → 继续。
                row_id = row["id"]
                try:
                    conn.execute("UPDATE events SET status = 'done' WHERE id = ?", (row_id,))
                    conn.commit()
                except Exception:
                    pass
                logger.warning("SQLiteEventBus: 跳过损坏事件 row %d: %s", row_id, e)
                if not matched:
                    last_skip = row_id
                continue
            if not self._is_visible(evt):
                if first_gated is None:
                    first_gated = row["id"]
                continue
            if event_types is not None and evt.type not in event_types:
                # P3-8 (at-least-once): 跳过只推进到第一个 matched 之前 — matched 可能
                #   未被 ack（调用方崩溃），游标越过 = 永不重投。已返回的事件之后不推进。
                if not matched:
                    last_skip = row["id"]  # 类型不属于本消费者 → 跳过
                continue
            if self._routing_match(evt, consumer_id, capabilities, target_aliases):
                matched.append(evt)
            else:
                if not matched:
                    last_skip = row["id"]
        if first_gated is not None:
            last_skip = min(last_skip, first_gated - 1)
        return matched, last_skip, first_gated

    def find_pending_preempt(self) -> list[Event]:
        """: 查所有 pending preempt 事件 — daemon abort 中断路径。

        绕过 list_events 的 ORDER BY id ASC LIMIT 限制 — 专门查 type='preempt'
        且 status='pending' 的事件, 按 id DESC (最新优先), 确保 abort 信号不漏。
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE type = 'preempt' AND status = 'pending'"
                " ORDER BY id DESC LIMIT 10"
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def count_events_since(self, seconds: float = 60.0) -> int:
        """ 事件风暴监控 (2026-08-08 事故): 统计最近 seconds 秒内新增事件数。

        2026-08-08 17:00-17:01 循环事故: 87 秒产生 5000+ 事件 + 1000 万 token 损失
        (tool_result 广播被子 agent 消费喂 LLM)。daemon 周期性调用本方法,
        超阈值 → 记 ERROR 告警 (可观测, 防同类事故无声烧 token)。


        排除瞬时流式事件 (agent_delta/assistant_delta/tool_start/tool_result) —
        流式输出**每 token 一条 delta**, 多 agent 同时流式回复时轻松 >3000/60s,
        是正常流量不是循环。只统计有语义的事件 (消息/委派/域事件/汇报)。
        """
        from datetime import datetime
        cutoff = (datetime.now() - timedelta(seconds=seconds)).isoformat(timespec="seconds")
        with self._connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM events WHERE ts >= ? "
                "AND type NOT IN ('agent_delta', 'assistant_delta', "
                "'tool_start', 'tool_result')",
                (cutoff,)
            ).fetchone()[0]

    def discard_event(self, event_id: str) -> bool:
        """P-3 (2026-08-06): 丢弃单条事件 (置 done) — 供 /api/v2/events/ack 丢弃 poison。

        不做游标 barrier (丢弃是显式操作, 不等 ack 语义)。重复丢弃/不存在 → False。
        """
        seq = _parse_seq(event_id)
        if seq is None:
            return False
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE events SET status = 'done' WHERE id = ? AND status = 'pending'",
                (seq,))
            conn.commit()
            return (cur.rowcount or 0) > 0

    def ack(self, consumer_id: str, event_id: str, failed: bool = False,
            keep_pending: bool = False) -> bool:
        """确认处理完成（推进游标）。failed=True → 永久跳过 + 留审计。


        agent 收不到 MEMORY_SUMMARY): 本消费者**只推进自己的游标, 不改全局 status**
        — 事件保持 pending, 其他消费者仍可读到。用于 MEMORY_SUMMARY 这类
        **多消费者共享**事件: MemoryWritePipeline (确定性写库) 与 memory-manager_N
        AgentLoop (简短收条) 都消费同一事件; 曾流水线先 ack → status=done →
        AgentLoop consume 只读 pending → 永远读不到 → 收条消失 (且偶尔能收到
        是竞争时序运气)。注意: 事件最终由**最后消费的消费者**正常 ack 收尾
        (AgentLoop ack_all 会置 done), 否则永久 pending (僵尸场景已有恢复兜底)。
        """
        seq = _parse_seq(event_id)
        if seq is None:
            return False
        with self._lock, self._connect() as conn:
            # 只有 status=pending 的事件才能被 ack（防止重复推进游标）
            row = conn.execute(
                "SELECT status FROM events WHERE id = ?", (seq,)
            ).fetchone()
            if row is None or row["status"] != "pending":
                return False
            if not keep_pending:
                conn.execute(
                    "UPDATE events SET status = ? WHERE id = ?",
                    ("failed" if failed else "done", seq),
                )
            # 游标 barrier: 不得越过未到点的 pending 事件（防 orphan — 25 定时事件）
            now = datetime.now().isoformat(timespec="seconds")
            barrier = conn.execute(
                """
                SELECT MIN(id) FROM events
                WHERE id < ? AND status = 'pending'
                  AND wake_at IS NOT NULL AND wake_at > ?
                """,
                (seq, now),
            ).fetchone()[0]
            new_cursor = (barrier - 1) if barrier is not None else seq
            new_cursor = max(new_cursor, self._cursor(conn, consumer_id))
            self._set_cursor(conn, consumer_id, new_cursor)
            conn.commit()
        return True

    def get_cursor(self, consumer_id: str) -> int:
        with self._lock, self._connect() as conn:
            return self._cursor(conn, consumer_id)

    def _group_members(self, conn: sqlite3.Connection, group: str) -> list[str]:
        """解析 group 名 → 成员实例 ID 集合。

        F14-backend (2026-08-06): 从 events 表查已出现过的 source/target —
        属于该 group 的 agent ID (exact group 或 group_N 模式, N 为数字)。
        若 agent_resolver 可用 → 用它校验; 否则基于事件历史推测。
        """
        ids: set[str] = {group}
        # 从已有事件中找匹配 group 或 group_N 模式的 source/target
        try:
            rows = conn.execute(
                "SELECT DISTINCT source FROM events WHERE source = ? OR source GLOB ?",
                (group, f"{group}_[0-9]*")
            ).fetchall()
            for r in rows:
                ids.add(r[0])
            rows = conn.execute(
                "SELECT DISTINCT target FROM events WHERE target = ? OR target GLOB ?",
                (group, f"{group}_[0-9]*")
            ).fetchall()
            for r in rows:
                if r[0]:
                    ids.add(r[0])
        except Exception:
            pass
        # agent_resolver 辅助: 检查 group 是否是合法 agent id
        if self._agent_resolver is not None:
            try:
                resolved = self._agent_resolver(group)
                if resolved is not None and hasattr(resolved, "id"):
                    ids.add(resolved.id)
            except Exception:
                pass
        return sorted(ids)

    def search(self, query: str, group: str | None = None,
               limit: int = 50) -> list[dict]:
        """F14: 全文搜索 events payload/content — Ctrl+K 消息搜索后端。


        source/target (实例 ID 如 "coding_1") → SQL = 不匹配 → 恒 0 条。
        现: 经 _group_members 展开为实例 ID 集合 → IN (...) 查询。

        Args:
            query: 搜索关键词 (LIKE %query%)
            group: 可选按 group 过滤 (模板名, 展开为 member IDs)
            limit: 返回上限
        Returns:
            [{id, source, target, type, payload, ts, seq}]
        """
        q = f"%{query}%"
        with self._lock, self._connect() as conn:
            if group:
                # 展开 group → member id 集合
                member_ids = self._group_members(conn, group)
                if not member_ids:
                    member_ids = [group]  # 兜底: 直接匹配
                placeholders = ",".join("?" * len(member_ids))
                # source IN (...) OR target IN (...) — 两处各需 member_ids
                rows = conn.execute(
                    f"SELECT id, type, source, target, priority, payload, ts, status "
                    f"FROM events WHERE payload LIKE ? "
                    f"AND (source IN ({placeholders}) OR target IN ({placeholders})) "
                    f"ORDER BY id DESC LIMIT ?",
                    [q] + list(member_ids) + list(member_ids) + [limit]
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, type, source, target, priority, payload, ts, status "
                    "FROM events WHERE payload LIKE ? "
                    "ORDER BY id DESC LIMIT ?",
                    (q, limit)
                ).fetchall()
            return [
                {
                    "id": _public_id(r["id"]),
                    "seq": r["id"],
                    "type": r["type"],
                    "source": r["source"],
                    "target": r["target"],
                    "priority": r["priority"],
                    "payload": r["payload"],
                    "ts": r["ts"],
                    "status": r["status"],
                }
                for r in rows
            ]

    def purge_done(self, older_than_s: int = 3600, vacuum: bool = False) -> int:
        """42 P5-18 (2026-08-04): 清理已终结的旧事件 (done/failed) — 事件表只增不减会无限膨胀。

        只删 status in (done, failed) 且 ts 早于 older_than_s 的事件 — pending 不动
        （可能仍在消费 / 定时未到点）。daemon 周期性调用, 可选 VACUUM 回收 db 空间。
        """
        from datetime import datetime
        cutoff = (datetime.now() - timedelta(seconds=older_than_s)).isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM events WHERE status IN ('done', 'failed') AND ts < ?",
                (cutoff,))
            deleted = cur.rowcount or 0
            if vacuum and deleted:
                conn.execute("VACUUM")
            conn.commit()
        return deleted

    def purge_transient(self, keep_recent: int = 5000, vacuum: bool = False) -> int:
        """ 2026-08-08: 清理瞬时事件 (assistant_delta/tool_start/tool_result) — 保留最近窗口。

        曾 24 万 assistant_delta 累积 29MB (占 99%)。流式 token 是瞬时数据, SSE 推流
        后无长期价值。保留最近 keep_recent 条 (SSE 重连推流需要), 更早的定期清理。
        对话事件 (human_request/assistant_text/域事件) 不动。
        """
        deleted = 0
        with self._lock, self._connect() as conn:
            max_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]
            cutoff_id = max_id - keep_recent
            cur = conn.execute(
                "DELETE FROM events WHERE status IN ('done','failed') AND id < ? "
                "AND type IN ('assistant_delta', 'tool_start', 'tool_result')",
                (cutoff_id,))
            deleted = cur.rowcount or 0
            conn.commit()
        # VACUUM 不能在有活动事务时执行 — 移到事务外单独跑 (purge_done 曾静默失败)
        if vacuum and deleted:
            with self._connect() as conn:
                conn.execute("VACUUM")
                conn.commit()
        return deleted

    def sweep_orphans(self) -> int:
        """清扫孤儿事件 — 42 P5-2: target 直连但无活跃消费者的事件（如 MEMORY_SUMMARY_ACK
        发给已下线/已归档 agent）永久 pending 堆积。无人会 ack → 置 done 防脏库无限涨。

        只动: status=pending 且 target 非空 且 target 不在消费者游标表（= 无消费者订阅）。
        保守: 不碰 capability/广播事件（可能还有消费者晚些消费），不碰有消费者的 target。
        """
        with self._lock, self._connect() as conn:
            consumers = {r["consumer_id"]
                         for r in conn.execute("SELECT consumer_id FROM consumer_cursors")}
            rows = conn.execute(
                "SELECT id FROM events WHERE status = 'pending'"
                " AND target IS NOT NULL AND target != ''"
            ).fetchall()
            swept = 0
            for r in rows:
                # 需要 target 才能判断; 从行里取 target
                row = conn.execute("SELECT target FROM events WHERE id = ?", (r["id"],)).fetchone()
                if row is None or row["target"] in consumers:
                    continue
                # P3-7 (2026-08-06): 组名/agent 别名 target（如 "coding"/"research"，经
                #   agent_resolver 可解析到该组 Manager）不是 consumer_id，但确实有潜在
                #   消费者 → 不能判孤儿。解析成功即保守跳过；解析不到 = 真孤儿才清。
                if self._agent_resolver is not None:
                    try:
                        resolved = self._agent_resolver(row["target"])
                    except Exception:
                        resolved = None
                    if resolved is not None:
                        continue
                conn.execute("UPDATE events SET status = 'done' WHERE id = ?", (r["id"],))
                swept += 1
            conn.commit()
        return swept

    def sweep_stale_cursors(self, older_than_s: int = 3600) -> int:
        """P5-22 (2026-08-05): 清理死游标 — consumer_cursors 行从不删除, 已停机消费者
        （daemon 重启后的旧 consumer / 归档的 worker agent）永久占行 → sweep_orphans 误判
        其 target 有消费者 → 孤儿事件永不清理。

        按 last_seen 心跳判定死亡: 活跃消费者每次 consume/_set_cursor 更新 last_seen,
        > older_than_s 无活动 = 死 → 删行。删后 sweep_orphans 才能清扫其 target 事件。
        保守: last_seen=0（老库迁移前数据）不删, 由下一次 consume 写入真实心跳。
        """
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM consumer_cursors WHERE last_seen > 0 AND last_seen < ?",
                (int(time.time()) - older_than_s,),
            )
            conn.commit()
            return cur.rowcount

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            by_status = {
                r["status"]: r["n"]
                for r in conn.execute(
                    "SELECT status, COUNT(*) AS n FROM events GROUP BY status"
                )
            }
            consumers = {
                r["consumer_id"]: r["last_read_id"]
                for r in conn.execute("SELECT * FROM consumer_cursors")
            }
            return {
                "backend": "sqlite",
                "db_path": str(self.db_path),
                "total": total,
                "by_status": by_status,
                "consumers": consumers,
            }

    # ── 内部工具 ──────────────────────────────────────────

    def _cursor(self, conn: sqlite3.Connection, consumer_id: str) -> int:
        row = conn.execute(
            "SELECT last_read_id FROM consumer_cursors WHERE consumer_id = ?",
            (consumer_id,),
        ).fetchone()
        return row["last_read_id"] if row else 0

    def _set_cursor(self, conn: sqlite3.Connection, consumer_id: str, seq: int) -> None:
        conn.execute(
            """
            INSERT INTO consumer_cursors (consumer_id, last_read_id, last_seen)
            VALUES (?, ?, ?)
            ON CONFLICT(consumer_id) DO UPDATE SET last_read_id = ?, last_seen = ?
            """,
            (consumer_id, seq, int(time.time()), seq, int(time.time())),
        )

    @staticmethod
    def _ensure_consumer(conn: sqlite3.Connection, consumer_id: str) -> None:
        """登记消费者游标行（无则插 0）— 让 consumer_cursors 表 = 活跃消费者全集。
        供 sweep_orphans 判断"target 直连的事件有无消费者订阅"。"""
        conn.execute(
            "INSERT OR IGNORE INTO consumer_cursors (consumer_id, last_read_id, last_seen) "
            "VALUES (?, 0, ?)",
            (consumer_id, int(time.time())),
        )

    @staticmethod
    def _is_visible(evt: Event) -> bool:
        """wake_at 到点才可见 (21  / 25 )。wake_at 为空 → 立即可见。"""
        if not evt.wake_at:
            return True
        from datetime import datetime

        try:
            wake = datetime.fromisoformat(evt.wake_at.replace("Z", "+00:00"))
        except ValueError:
            return True  # 无法解析的 wake_at 视为立即可见，不阻塞队列
        now = datetime.now(wake.tzinfo) if wake.tzinfo else datetime.now()
        return now >= wake

    def _routing_match(self, evt: Event, consumer_id: str,
                       capabilities: set[str],
                       target_aliases: set[str] | None = None) -> bool:
        """路由规则 (29 ): target 直连 > capability 广播 > 无路由广播。

        target_aliases (B6): 消费者响应的目标别名 — target 是该别名也路由本消费者
            （如 main AgentLoop 消费身份 main_1 同时认 target="main"）。
        agent_resolver 组名解析 (B10): target="coding" (组名) → 解析到该模板
            READY manager (coding_1) — 不再因精确字符串失配而无人消费。
        """
        if evt.target:
            if evt.target == consumer_id:
                return True
            if target_aliases and evt.target in target_aliases:
                return True
            # B10: 组名 → 该组 Manager 实例 id (agent_resolver 已配置时)
            if self._agent_resolver is not None:
                resolved = self._agent_resolver(evt.target)
                if resolved is not None and getattr(resolved, "id", None) == consumer_id:
                    return True
            return False
        if evt.capability:
            return evt.capability in capabilities
        return True  # 无 target 无 capability → 广播给所有消费者

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        payload = json.loads(row["payload"] or "{}")
        return Event(
            id=_public_id(row["id"]),
            seq=row["id"],
            type=row["type"],
            source=row["source"],
            target=row["target"],
            capability=row["capability"],
            priority=row["priority"],
            payload=payload,
            ts=row["ts"],
            wake_at=row["wake_at"],
            wait_event=row["wait_event"],
            protocol_type=row["protocol_type"] if "protocol_type" in row.keys() else None,
            reply_to=row["reply_to"] if "reply_to" in row.keys() else None,
            project=row["project"] if "project" in row.keys() else "",
            status=row["status"],
        )


def build_bus(config: dict[str, Any] | None = None) -> IEventBus:
    """根据 config/eventbus.yaml 构建总线 (31  一行配置切换)。

    config 形如 {"backend": "sqlite", "sqlite": {"path": "..."}}。
    目前只实现 sqlite；backend 未知时抛错，防止静默回退。
    """
    config = config or {}
    backend = config.get("backend", "sqlite")
    if backend == "sqlite":
        path = config.get("sqlite", {}).get("path", "state/event_bus.db")
        return SQLiteEventBus(path)
    raise ValueError(
        f"未知事件总线 backend {backend!r}（当前实现: sqlite）。"
    )
