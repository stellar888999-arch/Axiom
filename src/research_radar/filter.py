"""
Filter Agent — 论文过滤器



职责: 按兴趣权重 + research_brain 给论文打分 → 筛出高相关
模型: Flash (便宜)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════

@dataclass
class FilteredPaper:
    """过滤+打分后的论文"""
    id: str
    title: str
    authors: list[str]
    abstract: str
    source: str
    url: str
    published_date: str
    categories: list[str]
    citation_count: int

    # 打分
    relevance_score: float        # 0-5
    relevance_reason: str         # 为什么相关
    topics: list[str]             # 匹配的主题
    deep_read_candidate: bool = False  # 是否值得深读


# ═══════════════════════════════════════════════════════
# FilterAgent
# ═══════════════════════════════════════════════════════

class FilterAgent:
    """论文过滤器 — 兴趣权重 × 文本匹配。

    模型: Flash (扫描+过滤都是用便宜模型)
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        brain_dir: str = "research_kb/research_brain",
    ):
        self.weights = weights or {
            "Agent / Memory": 0.25,
            "Multimodal": 0.20,
            "Robotics": 0.15,
        }
        self.brain_dir = Path(brain_dir)

        # 关键词库 (每个主题对应的关键词)
        self.topic_keywords: dict[str, list[str]] = {
            "Agent / Memory": [
                "agent", "memory", "retrieval", "rag", "context", "planning",
                "reasoning", "tool use", "function call", "autonomous",
            ],
            "Multimodal": [
                "multimodal", "vision language", "visual", "image", "video",
                "audio", "cross-modal", "vlm", "vl",
            ],
            "Robotics": [
                "robot", "manipulation", "grasping", "locomotion", "ros",
                "sim-to-real", "isaac", "embodied", "vla", "policy",
            ],
            "World Model": [
                "world model", "dynamics", "prediction", "simulation",
                "latent", "state representation", "video prediction",
            ],
            "Reinforcement Learning": [
                "reinforcement learning", "rl", "policy gradient", "ppo",
                "reward", "q-learning", "actor-critic", "offline rl",
            ],
            "Transformer / Architecture": [
                "transformer", "attention", "architecture", "llm",
                "fine-tuning", "pretraining", "scaling", "moe",
            ],
        }

    def filter_and_rank(
        self,
        papers: list[dict],
        min_score: float = 2.5,
        max_papers: int = 10,
    ) -> list[FilteredPaper]:
        """过滤 + 排序 → 返回 top-N。

        Args:
            papers: ScanAgent 返回的原始论文列表
            min_score: 最低相关性分数 (低于此分不入选)
            max_papers: 最多返回几篇

        Returns:
            按 relevance_score 降序排列的 FilteredPaper 列表
        """
        scored: list[FilteredPaper] = []

        for paper in papers:
            score, reasons, topics = self._score_paper(paper)
            if score >= min_score:
                scored.append(FilteredPaper(
                    id=paper.get("id", ""),
                    title=paper.get("title", ""),
                    authors=paper.get("authors", []),
                    abstract=paper.get("abstract", ""),
                    source=paper.get("source", ""),
                    url=paper.get("url", ""),
                    published_date=paper.get("published_date", ""),
                    categories=paper.get("categories", []),
                    citation_count=paper.get("citation_count", 0),
                    relevance_score=round(score, 1),
                    relevance_reason="; ".join(reasons),
                    topics=topics,
                    deep_read_candidate=score >= 3.5,
                ))

        # 按分数降序 + citation_count 加成
        scored.sort(key=lambda p: (p.relevance_score + min(1.0, p.citation_count / 100),), reverse=True)
        return scored[:max_papers]

    def _score_paper(self, paper: dict) -> tuple[float, list[str], list[str]]:
        """给单篇论文打分。

        Returns:
            (score 0-5, [reasons], [matched_topics])
        """
        title = paper.get("title", "").lower()
        abstract = paper.get("abstract", "").lower()
        categories = [c.lower() for c in paper.get("categories", [])]
        text = f"{title} {abstract}"

        matched_topics: list[str] = []
        reasons: list[str] = []
        total_score = 0.0
        max_weight = max(self.weights.values()) if self.weights else 0.25

        for topic, weight in self.weights.items():
            keywords = self.topic_keywords.get(topic, [topic.lower()])
            match_count = sum(1 for kw in keywords if kw in text)

            if match_count > 0:

                # 才拿 1.25 分, 对 min_score=2.5 恒不达标 → 真实周报恒 0 篇。
                # 新公式: 匹配 1 词 ~1.5 分基线, 每词 +0.6, 权重缩放 (0-5 尺度)。
                base = 1.5 + 0.6 * (match_count - 1)
                topic_score = base * (0.5 + weight)  # 权重 0.15→0.65, 0.25→0.75 缩放
                total_score += min(5.0, topic_score)
                matched_topics.append(topic)
                reasons.append(f"matches '{topic}' ({match_count} keywords)")

        # arxiv 分类加成
        for cat in categories:
            for topic, keywords in self.topic_keywords.items():
                if any(kw.replace(" ", "-") in cat or kw in cat for kw in keywords):
                    total_score += 0.3
                    break

        # 归一化到 0-5
        normalized = min(5.0, total_score)

        # 检查 brain: 已理解的 → 降分 (避免重复推荐)
        if self._is_already_understood(title):
            normalized *= 0.3
            reasons.append("(already understood — score reduced)")

        return normalized, reasons[:3], matched_topics

    def _is_already_understood(self, title: str) -> bool:
        """检查这篇论文的技术是否已经理解过"""
        tech_path = self.brain_dir / "understood_tech.md"
        if not tech_path.exists():
            return False
        try:
            content = tech_path.read_text(encoding="utf-8").lower()
            title_lower = title.lower()
            return title_lower in content
        except Exception:
            return False
