"""


覆盖:
  CalendarSchedule.register + drain     — 新日历任务 = 一行注册 (零代码)
  label 去重 (周/weekday, 月/day)       — 同周期不重复
  weekday/day 规则匹配                  — 非调度日不触发

  内存态 (state_path=None)             — Radar 内置语义, 零落盘
  RadarSchedule 委托                   — B 类第一个实例 (测试兼容保留)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.events.schedule import CalendarSchedule


class _FakeAction:
    def __init__(self):
        self.calls: list[tuple[str, datetime]] = []

    def __call__(self, label: str, now: datetime) -> None:
        self.calls.append((label, now))


def test_register_and_fire_on_weekday(tmp_path: Path):
    sched = CalendarSchedule(state_path=tmp_path / "sched.json")
    action = _FakeAction()
    sched.register("weekly", ("weekday", 0), action)  # 每周一
    n = sched.drain(now=datetime(2026, 8, 3))  # 2026-08-03 周一
    assert n == 1
    assert len(action.calls) == 1
    assert action.calls[0][0] == "weekly"


def test_label_dedup_same_period(tmp_path: Path):
    sched = CalendarSchedule(state_path=tmp_path / "sched.json")
    action = _FakeAction()
    sched.register("weekly", ("weekday", 0), action)
    assert sched.drain(now=datetime(2026, 8, 3)) == 1   # 周一
    assert sched.drain(now=datetime(2026, 8, 3)) == 0   # 同周期去重
    assert len(action.calls) == 1


def test_fire_again_next_week(tmp_path: Path):
    sched = CalendarSchedule(state_path=tmp_path / "sched.json")
    action = _FakeAction()
    sched.register("weekly", ("weekday", 0), action)
    assert sched.drain(now=datetime(2026, 8, 3)) == 1   # W32 周一
    assert sched.drain(now=datetime(2026, 8, 10)) == 1  # W33 周一
    assert len(action.calls) == 2


def test_monthly_on_day(tmp_path: Path):
    sched = CalendarSchedule(state_path=tmp_path / "sched.json")
    action = _FakeAction()
    sched.register("monthly", ("day", 1), action)  # 每月 1 号
    assert sched.drain(now=datetime(2026, 8, 1)) == 1
    assert sched.drain(now=datetime(2026, 8, 1)) == 0  # 同月去重
    assert sched.drain(now=datetime(2026, 9, 1)) == 1  # 次月再触发
    assert len(action.calls) == 2


def test_offday_not_fired(tmp_path: Path):
    sched = CalendarSchedule(state_path=tmp_path / "sched.json")
    action = _FakeAction()
    sched.register("weekly", ("weekday", 0), action)
    assert sched.drain(now=datetime(2026, 8, 5)) == 0  # 周三
    assert action.calls == []


def test_multiple_jobs(tmp_path: Path):
    sched = CalendarSchedule(state_path=tmp_path / "sched.json")
    a1, a2 = _FakeAction(), _FakeAction()
    sched.register("weekly", ("weekday", 0), a1)
    sched.register("monthly", ("day", 1), a2)
    assert sched.drain(now=datetime(2026, 8, 3)) == 1    # 周一 → 只周报
    assert a1.calls and not a2.calls
    assert sched.drain(now=datetime(2026, 8, 1)) == 1    # 1号 → 只月报
    # 周报去重: 两次 drain 只触发 1 次 weekly (8/3), 8/1 不再重复
    assert len([c for c in a1.calls if c[0] == "weekly"]) == 1, f"周报应只调用1次, 实际: {a1.calls}"


def test_persistence_across_instances(tmp_path: Path):
    """持久去重: 新实例读到上次去重 state, 不重复触发 (25  崩溃恢复)。"""
    state = tmp_path / "sched.json"
    action = _FakeAction()
    s1 = CalendarSchedule(state_path=state)
    s1.register("monthly", ("day", 1), action)
    assert s1.drain(now=datetime(2026, 8, 1)) == 1
    assert len(action.calls) == 1

    # 新实例 (模拟重启) — 同周期不重复
    s2 = CalendarSchedule(state_path=state)
    s2.register("monthly", ("day", 1), action)
    assert s2.drain(now=datetime(2026, 8, 1)) == 0
    assert len(action.calls) == 1


def test_memory_state_no_file(tmp_path: Path):
    """state_path=None → 内存去重, 不落盘 (Radar 内置语义)。"""
    action = _FakeAction()
    s = CalendarSchedule(state_path=None)
    s.register("weekly", ("weekday", 0), action)
    assert s.drain(now=datetime(2026, 8, 3)) == 1
    assert s.drain(now=datetime(2026, 8, 3)) == 0
    assert not list(tmp_path.glob("schedule_state*"))


def test_action_failure_does_not_crash(tmp_path: Path):
    """周期任务失败 → 跳过不崩溃 (25  轻量不阻塞)。"""

    def boom(label, now):
        raise RuntimeError("boom")

    good = _FakeAction()
    s = CalendarSchedule(state_path=tmp_path / "sched.json")
    s.register("bad", ("weekday", 0), boom)
    s.register("good", ("weekday", 0), good)
    assert s.drain(now=datetime(2026, 8, 3)) == 1  # good 触发, bad 失败被吞
    assert len(good.calls) == 1


def test_radar_schedule_delegates():
    """RadarSchedule 保留接口, 内部委托 CalendarSchedule (TM-2 第一实例)。"""
    from datetime import datetime as _dt
    from src.research_radar.scheduler import RadarSchedule

    class _FakeRadar:
        def __init__(self):
            self.weekly_calls = 0
            self.monthly_calls = 0

        def run_weekly(self, label):
            self.weekly_calls += 1

        def run_monthly(self, label):
            self.monthly_calls += 1

    radar = _FakeRadar()
    sched = RadarSchedule(radar=radar, weekly_day=0, monthly_day=1)
    assert sched.drain(now=_dt(2026, 8, 3)) == 1   # 周一 → 周报
    assert sched.drain(now=_dt(2026, 8, 3)) == 0   # 去重
    assert radar.weekly_calls == 1
    assert radar.monthly_calls == 0
