"""系统级周期任务调度 (25  第二类 Timer) — B 类日历调度通用化 (TM-2)。


  A. tick 间隔维护  — daemon _ticks % N == 0   → daemon.py 内置 (TM-1 参数化 ✅)
  B. 日历调度       — 日期规则 + label 去重      → 本模块 (通用 CalendarSchedule, TM-2)
  C. 定时重投       — 事件 wake_at 到点可见       → runtime rate limit 重投 (TM-3 实例)

TM-2 设计: 新日历任务 = 注册一条 (label, rule, action)，零代码。

  state/schedule_state.json，重启后不重复触发。

与 RadarSchedule 的关系: RadarSchedule (research_radar/scheduler.py) 是 B 类的第一个
  实例，用硬编码周报/月报规则。本模块是通用抽象 — 新任务直接注册，不改 daemon。
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# 日期规则: (kind, value)
#   kind="weekday", value=0 (Mon)~6 (Sun)   → 每周几触发
#   kind="day",     value=1~31              → 每月几号触发
Rule = tuple[str, int]

# 动作签名: fn(label, now) -> None（label 已去重，幂等执行）
Action = Callable[[str, datetime], Any]


class CalendarSchedule:
    """B 类通用日历调度 — daemon pipeline 接口 (drain() 每 tick 调用)。

    用法:
        sched = CalendarSchedule(state_path="state/schedule_state.json")
        sched.register("weekly_report", ("weekday", 0), run_weekly)   # 周一
        sched.register("monthly_archive", ("day", 1), run_archive)    # 每月1号
        # 接 daemon: pipelines.append(sched)

    label 去重: 每周/weekday → "YYYY-Wxx"；每月/day → "YYYY-MM"。

    """

    def __init__(self, state_path: str | Path | None = "state/schedule_state.json"):
        self._jobs: dict[str, tuple[Rule, Action]] = {}
        # state_path=None → 内存去重 (不落盘; Radar 内置实例用, 测试零污染)。

        self.state_path = Path(state_path) if state_path else None
        self._last_run: dict[str, str] = self._load_state()

    # ── 注册 (TM-2: 新日历任务 = 一行注册, 零改 daemon) ──────

    def register(self, label: str, rule: Rule, action: Action) -> None:
        """注册一个日历任务。label 全局唯一（重复注册覆盖）。"""
        self._jobs[label] = (rule, action)

    # ── daemon pipeline 接口 ──────────────────────────────

    def drain(self, limit: int = 10, now: datetime | None = None) -> int:
        """daemon 每 tick 调用 — 到点且本周期未跑过 → 触发。返回触发数。"""
        ran = 0
        today = now or datetime.now()
        for label, (rule, action) in list(self._jobs.items()):
            period_label = self._period_label(rule, today)
            if period_label is None:
                continue
            if self._last_run.get(label) == period_label:
                continue  # 本周期已跑过 (label 去重)
            if not self._matches(rule, today):
                continue  # 未到日期
            try:
                action(label, today)
                self._last_run[label] = period_label
                self._save_state()
                ran += 1
            except Exception as exc:
                logger.warning("周期任务 %s 失败: %s", label, exc)
        return ran

    # ── 规则匹配 + label 派生 ─────────────────────────────

    @staticmethod
    def _matches(rule: Rule, now: datetime) -> bool:
        kind, value = rule
        if kind == "weekday":
            return now.weekday() == value
        if kind == "day":
            return now.day == value
        return False

    @staticmethod
    def _period_label(rule: Rule, now: datetime) -> str | None:
        """本周/本月 label（去重键）。未知规则 → None (不调度)。"""
        kind, _ = rule
        if kind == "weekday":
            return f"{now.year}-W{now.isocalendar()[1]:02d}"
        if kind == "day":
            return f"{now.year}-{now.month:02d}"
        return None



    def _load_state(self) -> dict[str, str]:
        if self.state_path is None:
            return {}  # 内存态 — 无持久 state
        try:
            if self.state_path.exists():
                return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_state(self) -> None:
        if self.state_path is None:
            return  # 内存态 — 不落盘 (Radar 内置实例语义)
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._last_run, ensure_ascii=False),
                           encoding="utf-8")
            os.replace(tmp, self.state_path)  # 原子写
        except OSError:
            pass

    def reset(self) -> None:
        """清空去重状态（测试/手动重跑用）。"""
        self._last_run = {}
        if self.state_path is not None:
            try:
                if self.state_path.exists():
                    self.state_path.unlink()
            except OSError:
                pass
