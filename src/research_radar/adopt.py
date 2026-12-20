"""
Adopt Bridge — 人桥唯一通道



/adopt <paper_id> [--project <name>] [--note "reason"]
→ 唯一将雷达知识迁移到项目知识库的通道
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════

@dataclass
class AdoptResult:
    """/adopt 执行结果"""
    success: bool
    paper_id: str
    target_project: str
    note: str
    fingerprint: str = ""        # 来源追溯指纹 (30_DATA_REPRODUCIBILITY.md)
    destination: str = ""         # 目标文件路径
    error: str = ""


# ═══════════════════════════════════════════════════════
# AdoptBridge
# ═══════════════════════════════════════════════════════

class AdoptBridge:
    """人桥 — 雷达知识的唯一出口。


    ① 从 research_kb/papers/ 取该论文结构化笔记
    ② 附加你的 note (为什么采用——追溯依据)
    ③ 写进目标项目 knowledge_base/references/
    ④ 回写 research_kb: adopted=true → 雷达标记已落地


    1. 只进知识库，不联动其他
    2. 双向记录
    3. fingerprint 按 30_DATA_REPRODUCIBILITY.md
    """

    def __init__(
        self,
        radar_kb_dir: str = "research_kb",
        projects_base: str = ".",
    ):
        self.radar_kb_dir = Path(radar_kb_dir)
        self.projects_base = Path(projects_base)
        self.adopted_log = self.radar_kb_dir / "adopted.log"

    def adopt(
        self,
        paper_id: str,
        project: str,
        note: str = "",
        topic: str = "",
        project_path: str = "",
    ) -> AdoptResult:
        """执行 /adopt — 将论文知识迁移到目标项目。

        Args:
            paper_id: 论文ID (如 2026-W31-001)
            project: 目标项目名 (如 demolab)
            note: 采用原因 (人类判断)
            topic: 论文主题 (用于 adopted.log 统计)

                拿到真实 path, 传入后直接用 — 消除按 name 猜路径的歧义
                (上级目录项目 vs 当前目录同名嵌套残留)。
        """
        # Step ①: 读取论文笔记
        note_path = self.radar_kb_dir / "papers" / f"{paper_id}.md"
        if not note_path.exists():
            return AdoptResult(
                success=False,
                paper_id=paper_id,
                target_project=project,
                note=note,
                error=f"Paper note not found: {note_path}",
            )

        paper_content = note_path.read_text(encoding="utf-8")

        # 提取论文信息
        title = self._extract_title(paper_content)

        # Step ②: 生成带 fingerprint 的导入内容
        fingerprint = self._generate_fingerprint(paper_id, project, note)
        timestamp = datetime.now().isoformat()

        adopted_content = [
            f"# Reference: {title}",
            f"",
            f"- **Source**: Research Radar — paper `{paper_id}`",
            f"- **Adopted by**: Human bridge (`/adopt`)",
            f"- **Adopted at**: {timestamp}",
            f"- **Adoption Note**: {note or '(no note provided)'}",
            f"- **Fingerprint**: `{fingerprint}`",
            f"",
            f"---",
            f"",
            paper_content,
        ]

        # Step ③: 写入目标项目

        #   ① project_path (前端从 /api/research-kb/projects 拿到的真实路径) — 最可靠
        #   ② 上级目录 <projects_base.parent>/<project>  (DemoLab/ExamplePaper 在工作区外)
        #   ③ projects_base/<project>  (当前目录下的子项目)
        # 曾用 `project_ref_dir.parent.parent.exists()` — projects_base="." 恒存在 → 永远走不到上级分支
        # 曾用 name 匹配 → 当前目录同名嵌套残留目录可能误判
        candidate_kb: Path | None = None
        if project_path:
            pp = Path(project_path)
            if (pp / "knowledge_base").is_dir() or (pp / "MEMORY.md").exists():
                candidate_kb = pp / "knowledge_base"
        if candidate_kb is None:
            alt_kb = self.projects_base.parent / project / "knowledge_base"
            if alt_kb.is_dir():
                candidate_kb = alt_kb
        if candidate_kb is None:
            local_kb = self.projects_base / project / "knowledge_base"
            if local_kb.is_dir():
                candidate_kb = local_kb
        if candidate_kb is None:
            # 兜底: 创建目标项目结构 (尽量放上级, 避免当前目录嵌套残留)
            candidate_kb = self.projects_base.parent / project / "knowledge_base"
        project_ref_dir = candidate_kb / "references"
        project_ref_dir.mkdir(parents=True, exist_ok=True)
        dest_path = project_ref_dir / f"radar_{paper_id}.md"
        dest_path.write_text("\n".join(adopted_content), encoding="utf-8")

        # Step ④: 回写 adopted.log
        log_entry = (
            f"{timestamp} | paper={paper_id} | project={project} | "
            f"topic={topic} | fingerprint={fingerprint} | note={note}\n"
        )
        with open(self.adopted_log, "a", encoding="utf-8") as f:
            f.write(log_entry)

        return AdoptResult(
            success=True,
            paper_id=paper_id,
            target_project=project,
            note=note,
            fingerprint=fingerprint,
            destination=str(dest_path),
        )

    def _generate_fingerprint(self, paper_id: str, project: str, note: str) -> str:
        """生成来源追溯指纹 (30_DATA_REPRODUCIBILITY.md)"""
        import hashlib
        source = f"radar:{paper_id}→{project}:{note}"
        return hashlib.sha256(source.encode()).hexdigest()[:16]

    def _extract_title(self, content: str) -> str:
        """从 markdown 内容提取标题"""
        for line in content.split("\n"):
            if line.startswith("# "):
                return line[2:].strip()
        return "Unknown Paper"

    def list_adopted(self, project: str = "") -> list[dict]:
        """列出已 adopt 的记录"""
        if not self.adopted_log.exists():
            return []

        records = []
        for line in self.adopted_log.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            parts = dict(
                item.split("=", 1)
                for item in line.split("|")
                if "=" in item
            )
            if not project or parts.get("project", "").strip() == project:
                records.append({k.strip(): v.strip() for k, v in parts.items()})

        return records

    def get_adoption_stats(self) -> dict:
        """统计采纳模式 (用于雷达自更迭 )"""
        records = self.list_adopted()
        stats: dict[str, int] = {}
        for r in records:
            topic = r.get("topic", "Other")
            stats[topic] = stats.get(topic, 0) + 1
        return {
            "total_adopted": len(records),
            "by_topic": stats,
            "by_project": {},
        }
