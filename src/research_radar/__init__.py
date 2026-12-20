"""
Research Radar — 论文雷达（独立模式）

对应知识库: 32_RESEARCH_RADAR.md

独立于任何具体科研项目的论文监控系统:
- 双频流水线: 周报 (快扫) + 月报 (深读)
- 四个 Agent: radar_main / scan / filter / deep_read
- 唯一人桥: /adopt 命令

零自动连接 — 雷达知识永不自动流入项目知识库。
"""

from .radar_main import RadarMain, RadarConfig
from .scan import ScanAgent
from .filter import FilterAgent
from .deep_read import DeepReadAgent
from .adopt import AdoptBridge, AdoptResult

__all__ = [
    "RadarMain",
    "RadarConfig",
    "ScanAgent",
    "FilterAgent",
    "DeepReadAgent",
    "AdoptBridge",
    "AdoptResult",
]
