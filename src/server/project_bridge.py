"""
R1 — Project Bridge: DemoLab-VLA Dogfooding

将 Research Agent 系统接入 DemoLab/π0.5 项目:
1. 扫描目标项目 knowledge_base/ → 导入 Memory
2. 设置 Agent Controller 的 project context
3. 跨项目 Tool 路由 (对 DemoLab 项目执行操作)

这是本系统的首次 dogfooding — 用自己的工具管理另一个科研项目。
"""

from __future__ import annotations

import json
import re
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════

@dataclass
class ProjectLink:
    """一个被本系统管理的目标项目"""
    name: str                    # "DemoLab-VLA"
    path: Path                   # 项目根目录
    kb_path: Path                # knowledge_base/ 路径
    claude_md: Path              # CLAUDE.md 入口
    description: str = ""
    status: str = "active"       # active | archived | paused

    # 自动发现的元信息
    kb_files: list[str] = field(default_factory=list)
    server_info: dict = field(default_factory=dict)
    scripts: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════
# Project Bridge
# ═══════════════════════════════════════════════════════

class ProjectBridge:
    """跨项目桥接器 — 将本系统接入目标项目。

    dogfooding 的核心: 本系统的 Memory/Task/Tool 层操作 DemoLab 项目。
    """

    def __init__(self, agent_root: str | Path = "."):
        self.agent_root = Path(agent_root)
        self.links: dict[str, ProjectLink] = {}
        self._discover_projects()

    # 项目入口文件优先级 (OpenCode 项目 ≠ CLAUDE.md)
    ENTRY_CANDIDATES = [
        ".opencode/agents/",         # OpenCode 项目 (最高优先级)
        "CLAUDE.md",                 # 传统 Claude Code 项目
        "AGENTS.md",                 # 开放标准
        "README.md",                 # 通用兜底
    ]

    def _find_entry(self, project_dir: Path) -> Path | None:
        """按优先级查找项目入口文件"""
        for candidate in self.ENTRY_CANDIDATES:
            p = project_dir / candidate
            if p.exists():
                return p if candidate.endswith(".md") else (project_dir / candidate)
        return None

    def _discover_projects(self) -> None:
        """自动发现相邻目录中的项目。

        支持多种入口格式:
        - OpenCode: .opencode/agents/ 目录
        - Claude Code: CLAUDE.md
        - 开放标准: AGENTS.md
        - 通用: README.md
        """
        desktop = self.agent_root.resolve().parent
        for entry in sorted(desktop.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name.startswith("."):
                continue

            entry_point = self._find_entry(entry)
            if entry_point is None:
                continue

            # 从入口文件/目录推断项目名和主文件
            if entry_point.is_dir():
                # .opencode/agents/ 目录 → 读第一个 agent markdown
                agent_files = list(entry_point.glob("*.md"))
                main_file = agent_files[0] if agent_files else None
            else:
                main_file = entry_point

            proj_name = self._infer_project_name(main_file) if main_file else entry.name
            kb_path = entry / "knowledge_base"

            self.links[proj_name] = ProjectLink(
                name=proj_name,
                path=entry,
                kb_path=kb_path if kb_path.exists() else (entry / "memory"),
                claude_md=main_file or (entry / "README.md"),
                description=self._extract_description(main_file) if main_file else "",
            )

    def _extract_description(self, claude_md: Path) -> str:
        """从目标项目的 CLAUDE.md 提取一句描述"""
        if not claude_md.exists():
            return ""
        first_lines = claude_md.read_text(encoding="utf-8")[:500]
        for line in first_lines.split("\n"):
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith(">"):
                return line[:200]
        return ""

    def _infer_project_name(self, claude_md: Path) -> str:
        """从入口文件标题推断项目名。

        标题可能带 "—" 分隔符 (如 "# DemoLab + π₀.₅ — Agent 入口卡")，
        先匹配标识符 (DemoLab/π0.5)，再回落到普通标题 / 目录名。
        """
        content = claude_md.read_text(encoding="utf-8")[:200]
        for line in content.split("\n"):
            line = line.strip()
            if not line.startswith("# "):
                continue
            # 优先: 标题行含 DemoLab 标识符 (即使带 — 分隔)
            if "DemoLab" in line:
                return "DemoLab-VLA"
            # 次优: 无分隔符的普通标题
            if "—" not in line:
                return line[2:].strip()[:50]
        return claude_md.parent.name

    # ═══════════════════════════════════════════════════
    # 知识导入: DemoLab KB → 本系统 Memory
    # ═══════════════════════════════════════════════════

    def import_knowledge_base(
        self,
        project_name: str = "DemoLab-VLA",
        levels: tuple[int, ...] = (0, 1, 2),
    ) -> int:
        """将目标项目的 knowledge_base/ 导入本系统的 Memory。

        Level 映射:
        - DemoLab 00a-00b (索引/路线图)          → 本系统 Level 0 (Overview)
        - DemoLab 01-09 (架构/状态/服务器/训练)  → 本系统 Level 1 (Core)
        - DemoLab 10-19 (TODO/日志/经验)         → 本系统 Level 2 (Experience)

        Returns:
            导入的条目数
        """
        link = self.links.get(project_name)
        if not link:
            print(f"Project '{project_name}' not found")
            return 0

        from src.memory.memory_manager import MemoryManager, MemoryEntry, MemoryType, MemoryLevel
        import uuid

        memory = MemoryManager(base_path=self.agent_root / "memory")

        kb_files = list(link.kb_path.glob("*.md"))
        if not kb_files:
            print(f"No KB files found in {link.kb_path}")
            return 0

        imported = 0
        for f in kb_files:
            try:
                content = f.read_text(encoding="utf-8")
                title = self._extract_title(content) or f.stem

                # 根据文件名推断 Level
                level = self._infer_level(f.name)

                entry = MemoryEntry(
                    id=f"demolab-kb-{f.stem}",
                    type=MemoryType.FACT,
                    level=level,
                    title=f"[DemoLab] {title}",
                    content=content[:5000],  # 截断到 5000 字符
                    importance=0.8 if level.value <= 1 else 0.5,
                    tags=["demolab", "imported", f"kb:{f.stem}"],
                    reference=str(f),
                )
                memory.save(entry)
                imported += 1
            except Exception as e:
                print(f"  ⚠️ Failed to import {f.name}: {e}")

        print(f"Imported {imported} KB entries from {project_name} → Memory")
        return imported

    def _infer_level(self, filename: str) -> "MemoryLevel":
        """根据 DemoLab KB 文件名推断 Memory Level"""
        from src.memory.memory_manager import MemoryLevel

        name = filename.lower()
        # 00a-00b: 索引/路线图 → Overview
        if name.startswith("00"):
            return MemoryLevel.OVERVIEW
        # 01-09: 核心知识 (架构/状态/服务器/训练)
        if re.match(r'0[1-9]', name):
            return MemoryLevel.CORE
        # 10-99: 日志/经验/待办
        return MemoryLevel.EXPERIENCE

    def _extract_title(self, content: str) -> str:
        """从 Markdown 内容提取标题"""
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("# ") and not line.startswith("# 知识库"):
                return line[2:].strip()
        return ""

    # ═══════════════════════════════════════════════════
    # 项目状态扫描
    # ═══════════════════════════════════════════════════

    def scan_project(self, project_name: str = "DemoLab-VLA") -> dict:
        """扫描目标项目的当前状态。

        返回结构化的项目状态摘要，供 Agent Controller 加载 context。
        """
        link = self.links.get(project_name)
        if not link:
            return {"error": f"Project '{project_name}' not found"}

        info: dict[str, Any] = {
            "name": link.name,
            "path": str(link.path),
            "description": link.description,
            "scanned_at": datetime.now().isoformat(),
        }

        # KB 文件列表
        if link.kb_path.exists():
            info["kb_files"] = sorted([f.name for f in link.kb_path.glob("*.md")])

        # 提取服务器信息
        claude_content = link.claude_md.read_text(encoding="utf-8") if link.claude_md.exists() else ""
        info["server_accessible"] = "可达" in claude_content and "✅" in claude_content.split("可达")[0][-50:] if "可达" in claude_content else "unknown"

        # 提取 GPU 状态
        gpu_match = re.search(r'GPU[:\s]*([^\n]+)', claude_content)
        if gpu_match:
            info["gpu_info"] = gpu_match.group(1).strip()[:120]

        # 提取训练状态
        train_match = re.search(r'(V\d+[^\n]*ep[^\n]*)', claude_content)
        if train_match:
            info["training_status"] = train_match.group(1).strip()[:200]

        # 数据集
        datasets_dir = link.path / "datasets"
        if datasets_dir.exists():
            info["datasets"] = [d.name for d in datasets_dir.iterdir() if d.is_dir()]

        # 脚本
        scripts_dir = link.path / "scripts"
        if scripts_dir.exists():
            info["scripts"] = [s.name for s in scripts_dir.glob("*.py")]

        # Checkpoints
        ckpt_dir = link.path / "checkpoints"
        if ckpt_dir.exists():
            info["checkpoints"] = [c.name for c in ckpt_dir.iterdir() if c.is_dir()]

        return info

    # ═══════════════════════════════════════════════════
    # 操作接口: 对目标项目执行操作
    # ═══════════════════════════════════════════════════

    def execute_on_project(
        self,
        project_name: str,
        action: str,
        **kwargs,
    ) -> dict:
        """在目标项目上执行操作。

        这是 dogfooding 的核心接口 — Agent Controller 通过此方法
        调度 Worker 对 DemoLab 项目执行具体操作。

        Args:
            project_name: 目标项目名
            action: "scan" | "git_status" | "check_server" | "read_file" | "list_dir"

        Returns:
            操作结果 dict
        """
        link = self.links.get(project_name)
        if not link:
            return {"ok": False, "error": f"Project '{project_name}' not found"}

        import subprocess

        if action == "scan":
            return {"ok": True, "data": self.scan_project(project_name)}

        elif action == "git_status":
            result = subprocess.run(
                ["git", "-C", str(link.path), "status", "--short"],
                capture_output=True, text=True, timeout=15,
            )
            return {
                "ok": result.returncode == 0,
                "output": result.stdout.strip(),
                "error": result.stderr.strip(),
                "dirty": len(result.stdout.strip().split("\n")) if result.stdout.strip() else 0,
            }

        elif action == "git_log":
            n = kwargs.get("n", 5)
            result = subprocess.run(
                ["git", "-C", str(link.path), "log", "--oneline", f"-{n}"],
                capture_output=True, text=True, timeout=15,
            )
            return {"ok": True, "output": result.stdout.strip()}

        elif action == "read_file":
            filepath = kwargs.get("file", "")
            fp = link.path / filepath
            if not fp.exists():
                return {"ok": False, "error": f"File not found: {filepath}"}
            content = fp.read_text(encoding="utf-8", errors="replace")
            return {"ok": True, "content": content[:5000], "size": len(content)}

        elif action == "list_dir":
            subpath = kwargs.get("path", "")
            d = link.path / subpath if subpath else link.path
            if not d.exists():
                return {"ok": False, "error": f"Dir not found: {subpath}"}
            items = []
            for item in sorted(d.iterdir()):
                items.append({
                    "name": item.name,
                    "type": "dir" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                })
            return {"ok": True, "items": items}

        return {"ok": False, "error": f"Unknown action: {action}"}

    # ═══════════════════════════════════════════════════
    # 上下文注入: 为 Agent 准备 DemoLab context
    # ═══════════════════════════════════════════════════

    def build_context(self, project_name: str = "DemoLab-VLA") -> str:
        """构建注入到 Agent 会话的 DemoLab 项目上下文。

        按照 Memory 注入策略 (D2): 放入 user message 内部，不碰 system prefix。
        """
        scan = self.scan_project(project_name)
        if "error" in scan:
            return f"[DemoLab project not accessible: {scan['error']}]"

        parts = [
            f"<project-context project=\"{project_name}\">",
            f"  <description>{scan.get('description', '')}</description>",
            f"  <training>{scan.get('training_status', 'unknown')}</training>",
            f"  <server>{scan.get('server_accessible', 'unknown')}</server>",
            f"  <gpu>{scan.get('gpu_info', 'unknown')}</gpu>",
            f"  <kb-files>{', '.join(scan.get('kb_files', [])[:15])}</kb-files>",
            f"  <datasets>{', '.join(scan.get('datasets', [])[:10])}</datasets>",
            f"  <scripts>{', '.join(scan.get('scripts', [])[:10])}</scripts>",
            f"</project-context>",
        ]
        return "\n".join(parts)


# ═══════════════════════════════════════════════════════
# CLI: 手动 dogfooding 入口
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    # 作为脚本运行时 (python src/server/project_bridge.py)，
    # sys.path[0] = src/server，需把项目根目录加回，否则 `import src.*` 失败
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    bridge = ProjectBridge()

    if len(sys.argv) < 2:
        print("Usage: python project_bridge.py <command> [args...]")
        print("Commands: scan | import | context | git | ls <path>")
        print(f"Projects: {list(bridge.links.keys())}")
        sys.exit(1)

    cmd = sys.argv[1]
    proj = sys.argv[2] if len(sys.argv) > 2 else "DemoLab-VLA"

    if cmd == "scan":
        import json as _json
        print(_json.dumps(bridge.scan_project(proj), indent=2, ensure_ascii=False, default=str))

    elif cmd == "import":
        bridge.import_knowledge_base(proj)

    elif cmd == "context":
        print(bridge.build_context(proj))

    elif cmd == "git":
        print(bridge.execute_on_project(proj, "git_status")["output"] or "clean")
        print("---")
        print(bridge.execute_on_project(proj, "git_log", n=5)["output"])

    elif cmd == "ls":
        subpath = sys.argv[3] if len(sys.argv) > 3 else ""
        result = bridge.execute_on_project(proj, "list_dir", path=subpath)
        for item in result.get("items", []):
            t = "📁" if item["type"] == "dir" else "📄"
            print(f"  {t} {item['name']}")

    else:
        print(f"Unknown command: {cmd}")
