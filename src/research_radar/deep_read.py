"""
Deep Read Agent — 论文精读器



职责: 对高价值论文精读 → 结构化笔记 → papers/ 目录
模型: Pro (深读需要推理能力)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════

@dataclass
class DeepReadNote:
    """精读产出的结构化笔记"""
    paper_id: str
    title: str
    url: str


    key_contribution: str       # 核心贡献 (一句话)
    method_summary: str          # 方法总结 (2-3句话)
    key_results: str             # 关键结果
    limitations: str             # 局限性
    relevance_assessment: str    # 与你的项目的相关性评估
    potential_ideas: str         # 潜在的落地思路

    # 元数据
    deep_read_date: str = ""
    confidence: float = 0.7      # 理解置信度


# ═══════════════════════════════════════════════════════
# DeepReadAgent
# ═══════════════════════════════════════════════════════

class DeepReadAgent:
    """论文精读器 — 对高价值论文生成结构化笔记。

    模型: Pro (需要推理能力来理解方法论、评估相关性)
    触发: 月报流水线中 relevance_score >= 3.5 的论文

    流程:
    1. 读论文 (通过 paper_read Tool / PDF extraction)
    2. 提取关键信息 → 填 DeepReadNote 结构化字段
    3. 评估与当前项目的相关性 (查 current_projects.md)
    4. 产出 papers/<id>.md 结构化笔记
    """

    def __init__(self, brain_dir: str = "research_kb/research_brain", service=None):
        from pathlib import Path
        self.brain_dir = Path(brain_dir)

        self._service = service  # DeepSeekService | None

    def _llm_service(self):
        if self._service is not None:
            return self._service
        try:
            from src.deepseek.service import DeepSeekService
            # 38 C2: model_hint 参与真实选模型 — 规格 26 research 深读 → Pro
            self._service = DeepSeekService(model="deepseek-v4-pro")
        except Exception:
            self._service = None
        return self._service

    def read(self, paper: Any) -> DeepReadNote:
        """精读一篇论文 → 结构化笔记。

        Args:
            paper: FilteredPaper 或带 title/abstract/url 的 dict

        Returns:
            DeepReadNote — 结构化笔记
        """
        from datetime import datetime

        title = getattr(paper, "title", "") or paper.get("title", "")
        paper_id = getattr(paper, "id", "") or paper.get("id", "")
        url = getattr(paper, "url", "") or paper.get("url", "")
        abstract = getattr(paper, "abstract", "") or paper.get("abstract", "")

        # Step 1: 读取全文 (通过 paper_read Tool)
        full_text = self._fetch_full_text(url, title)

        # Step 2: 提取结构化信息 (LLM 优先, 失败回退启发式)
        note = self._extract_structured(title, abstract, full_text)

        # Step 3: 评估相关性 (查 current_projects.md)
        note.relevance_assessment = self._assess_relevance(title, abstract)
        note.potential_ideas = self._generate_ideas(title, abstract)

        note.paper_id = paper_id
        note.title = title
        note.url = url
        note.deep_read_date = datetime.now().isoformat()

        return note

    def _fetch_full_text(self, url: str, title: str) -> str:
        """获取论文全文。

        实际部署: 调用 paper_read Tool → PDF extraction → text。
        当前: 返回 abstract (占位)。
        """
        # TODO: 接入 paper_read Tool
        # full_text = ToolRegistry.execute("paper", action="read", url=url)
        return f"[Full text for '{title}' — paper_read Tool integration pending]"

    def _extract_structured(self, title: str, abstract: str, full_text: str) -> DeepReadNote:
        """从全文/摘要中提取结构化信息 — LLM 优先，失败回退启发式 (38 A3)。"""
        svc = self._llm_service()
        if svc is not None and svc.available():
            try:
                note = self._llm_extract(title, abstract, full_text)
                if note is not None:
                    logger.info("DeepRead: LLM 精读 %s", title[:40])
                    return note
            except Exception as exc:
                logger.warning("DeepRead LLM 提取失败, 回退启发式: %s", exc)
        return self._heuristic_extract(title, abstract, full_text)

    def _llm_extract(self, title: str, abstract: str, full_text: str) -> DeepReadNote | None:
        """用 DeepSeek 对论文做结构化精读 — 输出 6 个结构化字段。"""
        from src.model_adapter.base import ModelMessage
        prompt = (
            "你是科研论文精读助手。基于论文信息，输出结构化笔记（JSON）。\n"
            f"标题: {title}\n"
            f"摘要: {abstract[:3000]}\n"
            f"全文(节选): {full_text[:2000]}\n"
            "只输出一行 JSON:\n"
            '{"key_contribution": "核心贡献一句话", "method_summary": "方法总结2-3句", '
            '"key_results": "关键结果", "limitations": "局限性", '
            '"relevance_assessment": "与机器人/具身智能/科研agent项目的相关性", '
            '"potential_ideas": "潜在的落地思路"}'
        )
        svc = self._llm_service()
        resp = svc.complete([ModelMessage(role="user", content=prompt)],
                            temperature=0.3, max_tokens=1200)
        return _parse_deepread_note(resp.content, title)

    def _heuristic_extract(self, title: str, abstract: str, full_text: str) -> DeepReadNote:
        """回退: 基于 abstract 的规则提取（原占位实现，无 key/LLM 失败时）。"""
        lower_abs = abstract.lower()

        # 贡献: 找 "propose" / "present" / "introduce" 附近的句子
        contribution = self._find_sentence(abstract, [
            "propose", "present", "introduce", "novel", "new approach",
        ]) or abstract[:200]

        # 方法
        method = self._find_sentence(abstract, [
            "method", "architecture", "framework", "pipeline", "model",
        ]) or abstract[50:200]

        # 结果
        results = self._find_sentence(abstract, [
            "result", "achieve", "outperform", "improve", "state-of-the-art", "sota",
        ]) or f"Results extracted from abstract for {title}"

        # 局限
        limitations = self._find_sentence(abstract, [
            "limitation", "future work", "however", "challenge", "remains",
        ]) or "Not explicitly stated in abstract"

        return DeepReadNote(
            paper_id="",
            title=title,
            url="",
            key_contribution=contribution[:200],
            method_summary=method[:300],
            key_results=results[:200],
            limitations=limitations[:200],
            relevance_assessment="",
            potential_ideas="",
        )

    def _find_sentence(self, text: str, keywords: list[str]) -> str | None:
        """在文本中找包含关键词的第一个句子"""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        for kw in keywords:
            for s in sentences:
                if kw in s.lower():
                    return s.strip()
        return None

    def _assess_relevance(self, title: str, abstract: str) -> str:
        """评估与当前项目的相关性 (查 current_projects.md)"""
        projects_path = self.brain_dir / "current_projects.md"
        if not projects_path.exists():
            return "No current projects registered — relevance unknown."

        try:
            projects = projects_path.read_text(encoding="utf-8")
            title_lower = title.lower()
            abstract_lower = abstract.lower()

            # 查每个项目是否相关
            relevant = []
            for line in projects.split("\n"):
                if line.startswith("- "):
                    project_name = line[2:].strip()
                    # 简单关键词匹配
                    proj_keywords = project_name.lower().split()
                    matches = sum(1 for kw in proj_keywords if kw in title_lower or kw in abstract_lower)
                    if matches > 0:
                        relevant.append(project_name)

            if relevant:
                return f"Potentially relevant to: {', '.join(relevant)}"
            return "No direct relevance to current projects detected."
        except Exception:
            return "Relevance assessment unavailable."

    def _generate_ideas(self, title: str, abstract: str) -> str:
        """生成潜在的落地思路 (基于论文的启发)"""
        # 占位实现 — 实际部署用 Pro 模型生成
        text = (title + " " + abstract).lower()

        ideas = []
        if any(kw in text for kw in ["agent", "memory", "planning"]):
            ideas.append("Explore applying the agent architecture to DemoLab-VLA task planning")
        if any(kw in text for kw in ["multimodal", "vision", "visual"]):
            ideas.append("Consider the visual encoding approach for robot perception pipeline")
        if any(kw in text for kw in ["transformer", "attention", "architecture"]):
            ideas.append("Evaluate whether the proposed architecture can replace current backbone")
        if any(kw in text for kw in ["world model", "dynamics", "prediction"]):
            ideas.append("Assess world model approach for sim-to-real transfer")
        if any(kw in text for kw in ["reinforcement", "policy", "rl"]):
            ideas.append("Check if the RL method improves policy learning efficiency")

        if not ideas:
            ideas.append("No immediate application identified — file for future reference")

        return "; ".join(ideas)


# ═══════════════════════════════════════════════════════════════
# LLM 笔记解析
# ═══════════════════════════════════════════════════════════════

def _parse_deepread_note(content: str, title: str) -> DeepReadNote | None:
    """从 LLM 输出解析结构化笔记 — 优先 JSON，失败返回 None（调用方回退启发式）。"""
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if not (0 <= start < end):
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    fields = ["key_contribution", "method_summary", "key_results",
              "limitations", "relevance_assessment", "potential_ideas"]
    if not all(isinstance(data.get(f), str) and data.get(f) for f in fields):
        return None
    return DeepReadNote(
        paper_id="",
        title=title,
        url="",
        key_contribution=data["key_contribution"].strip(),
        method_summary=data["method_summary"].strip(),
        key_results=data["key_results"].strip(),
        limitations=data["limitations"].strip(),
        relevance_assessment=data["relevance_assessment"].strip(),
        potential_ideas=data["potential_ideas"].strip(),
        confidence=0.7,
    )
