"""
Radar 双频调度 — 接入 daemon pipeline (38 审计 A3: 双频从未被调度)。


  - 周报: 每周一 (weekly_scan_day=0, Python weekday 0=周一) 快扫 → 过滤 → 周报
  - 月报: 每月 1 号 (monthly_deep_day=1) 收集周报高相关论文 → 深读 → 月报

作为 EventBusDaemon 的 pipeline 接入 (daemon._tick 每轮调 drain())。

  (label 持久去重 + 日期规则 + 幂等)，Radar 是第一个实例。新日历任务直接注册
  CalendarSchedule，零改 daemon。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.events.schedule import CalendarSchedule


class RadarSchedule:
    """Radar 定时 pipeline — drain() 兼容 daemon 写锁 pipeline 接口。"""

    def __init__(self, radar=None, weekly_day: int = 0, monthly_day: int = 1,
                 radar_dir: str = "research_kb", state_path: str | None = None):
        if radar is None:
            from .radar_main import RadarMain, RadarConfig
            radar = RadarMain(RadarConfig(radar_dir=radar_dir))
        self.radar = radar
        self.weekly_day = weekly_day       # Python weekday(): 0=Mon ... 6=Sun
        self.monthly_day = monthly_day     # 每月几号
        # TM-2: 委托通用 CalendarSchedule — 两个 job (周报/月报) 用 label 去重。
        #   默认内存态 (state_path=None) — 保持 Radar 原语义 (进程内去重, 零落盘);
        #   需要持久去重时显式传 state_path。
        self._sched = CalendarSchedule(state_path=state_path)
        self._sched.register("radar_weekly", ("weekday", weekly_day),
                             lambda label, now: self._run_weekly(label))
        self._sched.register("radar_monthly", ("day", monthly_day),
                             lambda label, now: self._run_monthly(label))

    def _run_weekly(self, label: str) -> None:
        self.radar.run_weekly(label)

    def _run_monthly(self, label: str) -> None:
        self.radar.run_monthly(label)

    def drain(self, limit: int = 10, now: datetime | None = None) -> int:
        """daemon pipeline 接口 — 到点且本周期未跑过 → 跑对应流水线。

        Args:
            limit: 兼容 pipeline 接口（未用）。
            now: 可注入当前时间（测试确定性；默认 datetime.now()）。

        Returns:
            本轮触发的流水线数 (0/1/2)。
        """
        return self._sched.drain(limit=limit, now=now)
