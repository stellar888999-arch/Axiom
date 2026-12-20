"""
Radar Main — 雷达主控 Agent



职责:
- 定时唤醒编排双频流水线 (周报/月报)
- 维护 research_brain 四块
- 产出人类可读报告
- 模型: Flash (日常), 复用 21 五态生命周期
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .scan import ScanAgent, ScanResult
from .filter import FilterAgent, FilteredPaper
from .deep_read import DeepReadAgent, DeepReadNote
from .adopt import AdoptBridge


# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class RadarConfig:
    """雷达配置 — 兴趣权重 + 阈值"""

    # 兴趣权重 (初始值，会被 adopted.log 反馈自更迭)
    interest_weights: dict[str, float] = field(default_factory=lambda: {
        "Agent / Memory": 0.25,
        "Multimodal": 0.20,
        "Robotics": 0.15,
        "World Model": 0.10,
        "Reinforcement Learning": 0.10,
        "Transformer / Architecture": 0.10,
        "Other": 0.10,
    })

    # 过滤阈值
    min_relevance_score: float = 2.5    # 低于此分 → 不入周报
    deep_read_threshold: float = 3.5     # 高于此分 → 月报深读候选

    # 周期
    weekly_scan_day: int = 0  # 周一 (Python weekday(): 0=Mon ... 6=Sun)
    monthly_deep_day: int = 1  # 每月1号

    # 论文源
    sources: list[str] = field(default_factory=lambda: ["arxiv", "semantic_scholar"])
    max_scan_results: int = 100   # 每次扫描最多拉几篇
    max_weekly_report: int = 10   # 周报最多几篇
    max_monthly_deep: int = 5     # 月报最多深读几篇


    # 英文查询词映射 (与 interest_weights key 一一对应, 逗号分隔多个词)。
    arxiv_query_terms: dict[str, str] = field(default_factory=lambda: {
        "Agent / Memory": "agent memory LLM",
        "Multimodal": "multimodal",
        "Robotics": "robot robotics manipulation",
        "World Model": "world model",
        "Reinforcement Learning": "reinforcement learning",
        "Transformer / Architecture": "transformer architecture",
        "Other": "deep learning",
    })

    # 目录
    radar_dir: str = "research_kb"
    papers_dir: str = "research_kb/papers"
    reports_dir: str = "research_kb/reports"
    brain_dir: str = "research_kb/research_brain"


# ═══════════════════════════════════════════════════════════════
# RadarMain
# ═══════════════════════════════════════════════════════════════

class RadarMain:
    """雷达主控 — 定时唤醒 + 编排流水线。

    使用方式:
        radar = RadarMain(config)
        radar.run_weekly()    # 周报
        radar.run_monthly()   # 月报
    """

    def __init__(self, config: RadarConfig | None = None):
        self.config = config or RadarConfig()
        self.scan_agent = ScanAgent(sources=self.config.sources)
        self.filter_agent = FilterAgent(weights=self.config.interest_weights)
        self.deep_read_agent = DeepReadAgent()
        self.adopt_bridge = AdoptBridge()

        # 确保目录存在
        for d in [self.config.papers_dir, self.config.reports_dir, self.config.brain_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════════════════════
    # 周报流水线 (快扫)
    # ═══════════════════════════════════════════════════════

    def run_weekly(self, week_label: str | None = None) -> str:
        """执行周报流水线:

        scan → filter → write weekly report
        """

        #   微调兴趣权重 — 曾 update_weights_from_adoption 有实现但从未被调用。
        try:
            self.update_weights_from_adoption()
        except Exception:
            pass

        if week_label is None:
            today = datetime.now()
            week_label = f"{today.year}-W{today.isocalendar()[1]:02d}"

        # Step 1: 扫描
        scan_results = self.scan_agent.scan_week(
            query_terms=self._build_query_terms(),
            max_results=self.config.max_scan_results,
        )

        # Step 2: 过滤 → 打分
        filtered = self.filter_agent.filter_and_rank(
            papers=scan_results,
            min_score=self.config.min_relevance_score,
            max_papers=self.config.max_weekly_report,
        )

        # Step 3: 写周报
        report_path = self._write_weekly_report(week_label, filtered)
        self._update_brain_after_scan(filtered)

        return report_path

    def _build_query_terms(self) -> list[str]:
        """从英文查询词映射构建 arxiv 搜索关键词 (中文 interest key 映射英文, 2026-08-03 修)。"""
        mapping = getattr(self.config, "arxiv_query_terms", None) or {}
        return list(mapping.values()) or list(self.config.interest_weights.keys())

    # ═══════════════════════════════════════════════════════
    # 月报流水线 (深读)
    # ═══════════════════════════════════════════════════════

    def run_monthly(self, month_label: str | None = None) -> str:
        """执行月报流水线:

        收集本月高相关论文 → deep_read → 结构化笔记 → 月报 → 更新 brain
        """

        try:
            self.update_weights_from_adoption()
        except Exception:
            pass

        if month_label is None:
            today = datetime.now()
            month_label = f"{today.year}-{today.month:02d}"

        # 收集本月所有扫描论文
        month_papers = self._collect_month_papers(month_label)
        if not month_papers:
            return self._write_empty_monthly(month_label)

        # 过滤高相关
        top_papers = self.filter_agent.filter_and_rank(
            papers=month_papers,
            min_score=self.config.deep_read_threshold,
            max_papers=self.config.max_monthly_deep,
        )

        # 深读
        deep_notes: list[DeepReadNote] = []
        for paper in top_papers:
            if not self._already_deep_read(paper.id):
                note = self.deep_read_agent.read(paper)
                self._save_deep_note(note)
                deep_notes.append(note)

        # 写月报
        report_path = self._write_monthly_report(month_label, top_papers, deep_notes)
        self._update_brain_after_deep(deep_notes)

        return report_path

    def _collect_month_papers(self, month_label: str) -> list[dict]:
        """收集本月所有周报中出现的论文


        (2026-W33), month_label 是 YYYY-MM (2026-08) → 永远匹配不上 → 月报恒空
        ("No papers collected")。改为读周报内容 "Generated:" 日期提取 YYYY-MM 匹配。
        """
        import re
        papers: list[dict] = []
        reports_dir = Path(self.config.reports_dir) / "weekly"
        if not reports_dir.exists():
            return papers

        for report_file in sorted(reports_dir.glob("*.md")):
            content = report_file.read_text(encoding="utf-8", errors="replace")
            # 从 "Generated: <ISO 时间>" 提取该周报的月份
            m = re.search(r"Generated:\s*(\d{4}-\d{2})", content)
            if not m or m.group(1) != month_label:
                continue
            # 解析周报中的论文条目
            for line in content.split("\n"):
                if line.startswith("### [id:"):
                    paper = self._parse_report_entry(line, content)
                    if paper:
                        papers.append(paper)
        return papers

    def _parse_report_entry(self, line: str, content: str) -> dict | None:
        """从周报 Markdown 条目解析论文信息



        """
        import re
        m = re.match(r'### \[id:\s*([^\]]+)\]\s*(.+)', line)
        if m:
            entry = {
                "id": m.group(1).strip(),
                "title": m.group(2).strip(),
                "source": "weekly_report",
                "url": "",
                "abstract": "",
            }
            # 从后续行解析 Abstract / Link
            entry_block = content.split(line, 1)[1] if line in content else ""
            am = re.search(r"\*\*Abstract\*\*:\s*(.+)", entry_block)
            if am:
                entry["abstract"] = am.group(1).strip()
            lm = re.search(r"\*\*Link\*\*:\s*(\S+)", entry_block)
            if lm:
                entry["url"] = lm.group(1).strip()
            return entry
        return None

    # ═══════════════════════════════════════════════════════
    # 报告生成
    # ═══════════════════════════════════════════════════════

    def _write_weekly_report(self, week_label: str, papers: list[FilteredPaper]) -> str:
        """生成周报 Markdown"""
        lines = [
            f"# Weekly Radar — {week_label}",
            f"Generated: {datetime.now().isoformat()}",
            f"Papers scanned: ~{self.config.max_scan_results} | Selected: {len(papers)}",
            "",
            "---",
            "",
        ]

        if not papers:
            lines.append("_No papers matched your interest profile this week._")
        else:
            for i, p in enumerate(papers):
                stars = "★" * min(5, int(p.relevance_score)) + "☆" * max(0, 5 - int(p.relevance_score))
                lines.extend([
                    f"### [id: {week_label}-{i+1:03d}] {p.title}",
                    f"- **Source**: {p.source}  |  **Topics**: {', '.join(p.topics)}",
                    f"- **Relevance**: {stars} ({p.relevance_score:.1f}/5)  — {p.relevance_reason}",
                    f"- **Abstract**: {p.abstract[:300]}{'...' if len(p.abstract) > 300 else ''}",
                    f"- **Link**: {p.url}",
                    "",
                ])

        path = Path(self.config.reports_dir) / "weekly" / f"{week_label}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def _write_monthly_report(
        self,
        month_label: str,
        top_papers: list[FilteredPaper],
        deep_notes: list[DeepReadNote],
    ) -> str:
        """生成月报 Markdown"""
        lines = [
            f"# Monthly Deep-Read — {month_label}",
            f"Generated: {datetime.now().isoformat()}",
            f"High-relevance papers: {len(top_papers)} | Deep-read: {len(deep_notes)}",
            "",
            "---",
            "",
            "## Deep-Read Notes",
            "",
        ]

        for note in deep_notes:
            lines.extend([
                f"### {note.title}",
                f"- **ID**: {note.paper_id}",
                f"- **Key Contribution**: {note.key_contribution}",
                f"- **Method**: {note.method_summary}",
                f"- **Results**: {note.key_results}",
                f"- **Limitations**: {note.limitations}",
                f"- **Relevance to You**: {note.relevance_assessment}",
                f"- **Potential Ideas**: {note.potential_ideas}",
                "",
            ])

        lines.extend([
            "---",
            "",
            "## Trend Summary",
            f"_Auto-generated trend analysis based on {len(top_papers)} high-relevance papers._",
            "",
        ])

        path = Path(self.config.reports_dir) / "monthly" / f"{month_label}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def _write_empty_monthly(self, month_label: str) -> str:
        path = Path(self.config.reports_dir) / "monthly" / f"{month_label}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# Monthly Deep-Read — {month_label}\n\nNo papers collected this month.\n", encoding="utf-8")
        return str(path)

    # ═══════════════════════════════════════════════════════
    # Brain 维护
    # ═══════════════════════════════════════════════════════

    def _update_brain_after_scan(self, filtered: list[FilteredPaper]) -> None:
        """扫描后更新 brain — 记录新出现的主题"""
        brain_dir = Path(self.config.brain_dir)
        potential_path = brain_dir / "potential_ideas.md"

        new_ideas = []
        for p in filtered[:3]:  # top 3
            new_ideas.append(f"- [{p.id}] {p.title} — {p.relevance_reason} ({p.relevance_score:.1f}/5)")

        if new_ideas:
            existing = potential_path.read_text(encoding="utf-8") if potential_path.exists() else "# Potential Ideas\n\n"
            timestamp = datetime.now().strftime("%Y-%m-%d")
            entry = f"\n## {timestamp}\n" + "\n".join(new_ideas) + "\n"
            potential_path.write_text(existing + entry, encoding="utf-8")

    def _update_brain_after_deep(self, notes: list[DeepReadNote]) -> None:
        """深读后更新 brain — 标记已理解的技术"""
        brain_dir = Path(self.config.brain_dir)
        tech_path = brain_dir / "understood_tech.md"

        new_tech = []
        for note in notes:
            new_tech.append(f"- [{note.paper_id}] {note.title} — {note.method_summary[:100]}")

        if new_tech:
            existing = tech_path.read_text(encoding="utf-8") if tech_path.exists() else "# Understood Technology\n\n"
            timestamp = datetime.now().strftime("%Y-%m-%d")
            entry = f"\n## {timestamp}\n" + "\n".join(new_tech) + "\n"
            tech_path.write_text(existing + entry, encoding="utf-8")

    def _already_deep_read(self, paper_id: str) -> bool:
        """检查论文是否已被深读"""
        papers_dir = Path(self.config.papers_dir)
        return any((papers_dir / paper_id).exists() for _ in [1]) or \
               Path(self.config.papers_dir, f"{paper_id}.md").exists()

    def _save_deep_note(self, note: DeepReadNote) -> str:
        """保存深读笔记"""
        path = Path(self.config.papers_dir) / f"{note.paper_id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = [
            f"# {note.title}",
            f"ID: {note.paper_id}",
            f"",
            f"## Key Contribution",
            note.key_contribution,
            f"",
            f"## Method Summary",
            note.method_summary,
            f"",
            f"## Key Results",
            note.key_results,
            f"",
            f"## Limitations",
            note.limitations,
            f"",
            f"## Relevance Assessment",
            note.relevance_assessment,
            f"",
            f"## Potential Ideas",
            note.potential_ideas,
        ]
        path.write_text("\n".join(content), encoding="utf-8")
        return str(path)

    # ═══════════════════════════════════════════════════════
    # 自更迭 (adopted.log 反馈)
    # ═══════════════════════════════════════════════════════

    def update_weights_from_adoption(self) -> None:
        """从 adopted.log 分析采纳模式 → 微调兴趣权重"""
        from src.paths import PROJECT_ROOT
        adopted_path = PROJECT_ROOT / "research_kb" / "adopted.log"
        if not adopted_path.exists():
            return

        topic_counts: dict[str, int] = {}
        for line in adopted_path.read_text(encoding="utf-8").split("\n"):
            if "topic:" in line.lower():
                topic = line.split("topic:")[-1].strip().rstrip(",")
                topic_counts[topic] = topic_counts.get(topic, 0) + 1

        total = sum(topic_counts.values()) or 1
        for topic, count in topic_counts.items():
            # 采纳得多的主题 +10% 权重
            boost = min(0.10, count / total)
            if topic in self.config.interest_weights:
                self.config.interest_weights[topic] = min(
                    0.50, self.config.interest_weights.get(topic, 0.10) + boost
                )
