"""
FF6 — 项目转换 ingestion: `research project add <path>` (10_TODO Phase 2.8)

解决「外项目加不进框架」: 把任意科研项目（有 CLAUDE.md/AGENTS.md/README.md 入口的目录）
转换为本系统管理的项目，五步:

  1. 校验      — 路径存在 + 入口文件可识别 (复用 ProjectBridge.ENTRY_CANDIDATES)
  2. profile + L0 — 写项目 profile (name/path/description/status) + L0 Overview 记忆
  3. KB 导入   — 扫描项目 knowledge_base/ → Memory (L0/L1/L2 分级, 复用 import_knowledge_base)
  4. registry+daemon — 引导注册分层 core agents (幂等, daemon.ensure_core_agents)
  5. AGENTS.md — 缺入口文件时生成 AGENTS.md 占位 (开放标准入口)

与 ProjectBridge 的关系: bridge 只做「自动发现相邻项目」; 本模块是「显式 add 任意路径」,
并落 profile 到 state/projects/ 让 registry/前端可见 (补 bridge 不落盘、跨进程不可见的缺口)。

用法:
    python -m src.server.project_ingest add <path> [--name 名字]
    python -m src.server.project_ingest list
    python -m src.server.project_ingest remove <name>
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .project_bridge import ProjectBridge


@dataclass
class IngestedProject:
    """一个已纳入框架的项目档案"""
    name: str
    path: str
    description: str = ""
    status: str = "active"          # active | archived
    entry: str = ""                 # 入口文件路径 (CLAUDE.md/AGENTS.md/...)
    ingested_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    l0_entries: int = 0             # 导入的 L0 记忆数
    kb_entries: int = 0             # 导入的 KB 记忆总数
    has_agents: bool = False        # 是否已引导注册 core agents
    parents: list[str] = field(default_factory=list)  # P13: 多父继承 (44)
    parent: str = ""                # I-1 (2026-08-05): 兼容别名, 读 parents[0] (44)

    def __post_init__(self):
        # P13 兼容: parent 单值 → parents[0], 双写保持一致
        if self.parent and not self.parents:
            self.parents = [self.parent]
        elif self.parents and not self.parent:
            self.parent = self.parents[0]


class ProjectIngest:
    """项目 ingestion — 五步 add 外部项目进框架。"""

    def __init__(self, agent_root: str | Path = "."):
        self.agent_root = Path(agent_root)
        self.state_dir = Path(agent_root) / "state" / "projects"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.state_dir / "ingested.jsonl"

    # ═══════════════════════════════════════════════════════
    # 五步主流程
    # ═══════════════════════════════════════════════════════

    def add(self, project_path: str | Path, name: str | None = None,
            parent: str | list[str] | None = None,
            parents: list[str] | None = None) -> dict:
        """Step 1-5: 校验 → profile+L0 → KB → registry+daemon → AGENTS.md

        I-1 (2026-08-05): 支持 --parent <父> — 子项目继承父 (子只读访问父, 44)。
        P13 (2026-08-06): 支持多父继承 — parent: str|list, parents: list。
        """
        target = Path(project_path).expanduser().resolve()
        if not target.is_dir():
            return {"ok": False, "error": f"路径不存在或不是目录: {target}"}

        # P13: 标准化 parent arg → parents list (兼容旧单值)
        # P13-1 (2026-08-06 P3): 曾 parent+parents 同传时 parents 覆盖 parent →
        #   同时传两者丢 parent 源。现合并两源再去重。
        parent_list: list[str] = []
        if parent:
            if isinstance(parent, list):
                parent_list.extend(str(p).strip() for p in parent if str(p).strip())
            else:
                parent_list.append(str(parent).strip())
        if parents:
            parent_list.extend(str(p).strip() for p in parents if str(p).strip())
        # 去重保序
        parent_list = list(dict.fromkeys(parent_list))

        # I-1/P13: 校验所有父项目已纳入 (继承链的父必须在 ingested.jsonl 里)
        if parent_list:
            existing = {p["name"]: p for p in self.list()}
            for pname in parent_list:
                if pname not in existing:
                    return {"ok": False,
                            "error": f"父项目 {pname} 未纳入 (先用 add 纳入父项目, 44 继承链)"}
            # 防自引用
            proj_name = name or self._infer_name(target, self._find_entry(target) or target / "README.md")
            if proj_name in parent_list:
                return {"ok": False, "error": f"项目不能继承自己: {proj_name}"}
            # P13-2 (2026-08-06 P3): 防跨代环 — 检查父链是否有父把本项目当祖先 (间接自引用)
            for pname in parent_list:
                chain = self.resolve_chain(pname)
                if chain.get("ok"):
                    ancestor_names = {rec.get("name") for rec in chain.get("chain", [])}
                    if proj_name in ancestor_names:
                        return {"ok": False,
                                "error": f"继承环: {proj_name} 是 {pname} 的祖先 (通过继承链 {pname} → ... → {proj_name} → {pname})"}

        # ── Step 1: 校验入口 ──────────────────────────────
        entry = self._find_entry(target)
        if entry is None:
            return {
                "ok": False,
                "error": (
                    f"{target.name} 无项目入口文件 "
                    f"(期望 {' / '.join(ProjectBridge.ENTRY_CANDIDATES)})。"
                    f"Step 5 可生成 AGENTS.md 但建议先有 CLAUDE.md/AGENTS.md。"
                ),
            }

        proj_name = name or self._infer_name(target, entry)

        # ── Step 2: profile + L0 ──────────────────────────
        kb_path = target / "knowledge_base"
        l0_entries = self._write_profile_and_l0(proj_name, target, entry, kb_path, parent_list)

        # ── Step 3: KB 导入 (L0/L1/L2 分级) ───────────────
        kb_imported = 0
        if kb_path.is_dir():
            bridge = ProjectBridge()
            # 临时把目标加进 links 以便复用 import_knowledge_base
            kb_imported = self._import_kb(proj_name, target, kb_path)

        # ── Step 4: registry + daemon 引导 ────────────────
        has_agents = self._ensure_core_agents()

        # ── Step 5: AGENTS.md 兜底入口 ────────────────────
        self._ensure_agents_md(target, entry)

        record = IngestedProject(
            name=proj_name,
            path=str(target),
            description=self._extract_desc(entry),
            entry=str(entry.relative_to(target)) if entry.is_relative_to(target) else str(entry),
            l0_entries=l0_entries,
            kb_entries=kb_imported,
            has_agents=has_agents,
            parents=parent_list,
            parent=(parent_list[0] if parent_list else ""),
        )
        self._save_record(record)

        return {
            "ok": True,
            "project": asdict(record),
            "steps": {
                "1_validate": "ok",
                "2_profile_l0": f"{l0_entries} 条 L0",
                "3_kb_import": f"{kb_imported} 条" if kb_path.is_dir() else "无 knowledge_base/",
                "4_registry_daemon": "core agents ready" if has_agents else "registry 不可用(跳过)",
                "5_agents_md": "已生成" if not entry.is_file() else "已存在",
            },
        }

    # ═══════════════════════════════════════════════════════
    # 分步实现
    # ═══════════════════════════════════════════════════════

    def _find_entry(self, target: Path) -> Path | None:
        for candidate in ProjectBridge.ENTRY_CANDIDATES:
            p = target / candidate
            if p.exists():
                return p
        return None

    def _infer_name(self, target: Path, entry: Path) -> str:
        # 优先从入口文件标题推断, 回落到目录名。
        # em-dash 标题 ("# X — 描述") 取 "—" 前缀 (08-01 同类 bug 教训: 直接回落目录名丢真名)
        try:
            if entry.is_file():
                first = entry.read_text(encoding="utf-8")[:200]
                for line in first.split("\n"):
                    line = line.strip()
                    if line.startswith("# "):
                        title = line[2:].strip()
                        # 标识符优先 (DemoLab 等) — 复用 bridge 逻辑
                        if "DemoLab" in title:
                            return "DemoLab-VLA"
                        return title.split("—")[0].strip() if "—" in title else title[:50]
        except Exception:
            pass
        return target.name

    def _extract_desc(self, entry: Path) -> str:
        try:
            bridge = ProjectBridge()
            return bridge._extract_description(entry) if entry.is_file() else ""
        except Exception:
            return ""

    def _write_profile_and_l0(
        self, name: str, target: Path, entry: Path, kb_path: Path,
        parents: list[str] | None = None,
    ) -> int:
        """Step 2: 落 profile 文件 + L0 Overview 记忆。返回 L0 条数。"""
        profile = {
            "name": name,
            "path": str(target),
            "description": self._extract_desc(entry),
            "entry": str(entry),
            "kb": str(kb_path) if kb_path.is_dir() else None,
            "status": "active",
            "parents": parents or [],  # P13-3 (2026-08-06 P3): 补 parents 字段
            "ingested_at": datetime.now().isoformat(timespec="seconds"),
        }
        profile_file = self.state_dir / f"{name}.json"
        profile_file.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # L0 Overview 记忆
        from src.memory.memory_manager import MemoryEntry, MemoryLevel, MemoryType

        memory = MemoryManagerProxy(self.agent_root).get()
        overview = (
            f"# {name}\n"
            f"路径: `{target}`\n"
            f"描述: {profile['description'] or '(无)'}\n"
            f"入口: `{profile['entry']}`\n"
            f"knowledge_base: {'存在' if kb_path.is_dir() else '无'}\n"
            f"纳入框架: {profile['ingested_at']}\n"
        )
        entry_obj = MemoryEntry(
            id=f"project-{name}-l0",
            type=MemoryType.FACT,
            level=MemoryLevel.OVERVIEW,
            title=f"[{name}] 项目概览 (ingested)",
            content=overview,
            importance=0.9,
            tags=["project", name, "ingested", "l0"],
            reference=str(target),
        )
        memory.save(entry_obj)
        return 1

    def _import_kb(self, name: str, target: Path, kb_path: Path) -> int:
        """Step 3: 复用 ProjectBridge 的 KB→Memory 导入。"""
        from src.memory.memory_manager import MemoryManager, MemoryEntry, MemoryLevel, MemoryType

        memory = MemoryManager(base_path=self.agent_root / "memory")
        imported = 0
        for f in sorted(kb_path.glob("*.md")):
            try:
                content = f.read_text(encoding="utf-8")
                title = self._first_h1(content) or f.stem
                fname = f.name.lower()
                if fname.startswith("00"):
                    level = MemoryLevel.OVERVIEW
                elif fname[0].isdigit():
                    level = MemoryLevel.CORE
                else:
                    level = MemoryLevel.EXPERIENCE
                memory.save(MemoryEntry(
                    id=f"{name}-kb-{f.stem}",
                    type=MemoryType.FACT,
                    level=level,
                    title=f"[{name}] {title}",
                    content=content[:5000],
                    importance=0.8 if level.value <= 1 else 0.5,
                    tags=["imported", "ingested", f"kb:{f.stem}"],
                    reference=str(f),
                ))
                imported += 1
            except Exception:
                continue
        return imported

    @staticmethod
    def _first_h1(content: str) -> str:
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("# ") and not line.startswith("# 知识库"):
                return line[2:].strip()
        return ""

    def _ensure_core_agents(self) -> bool:
        """Step 4: 引导注册分层 core agents (幂等)。失败不阻塞 — 返回是否成功。"""
        try:
            sys.path.insert(0, str(self.agent_root))
            from src.agent.registry import AgentRegistry
            from src.daemon import ensure_core_agents

            db_path = self.agent_root / "state" / "agent_registry.db"
            registry = AgentRegistry(str(db_path))
            ensure_core_agents(registry)
            return True
        except Exception:
            return False

    def _ensure_agents_md(self, target: Path, entry: Path) -> None:
        """Step 5: 缺 AGENTS.md 时生成开放标准占位入口。"""
        if (target / "AGENTS.md").exists():
            return
        if entry.name == "AGENTS.md":  # 已有 AGENTS.md 即入口
            return
        (target / "AGENTS.md").write_text(
            f"# AGENTS.md\n\n> 由 Research Agent 框架 ingestion 生成 ({datetime.now().strftime('%Y-%m-%d')})。\n"
            f"> 项目入口: `{entry.name}`\n",
            encoding="utf-8",
        )

    # ═══════════════════════════════════════════════════════
    # 记录 / 查询
    # ═══════════════════════════════════════════════════════

    def _save_record(self, record: IngestedProject) -> None:
        """P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃损坏 ingested 记录。"""
        records = self._load_records()
        records = [r for r in records if r["name"] != record.name]
        records.append(asdict(record))
        tmp = self.store_path.with_name(self.store_path.name + ".tmp")
        tmp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
            encoding="utf-8",
        )
        tmp.replace(self.store_path)

    def _load_records(self) -> list[dict]:
        if not self.store_path.exists():
            return []
        out = []
        for line in self.store_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def list(self) -> list[dict]:
        return self._load_records()

    def resolve_chain(self, name: str) -> dict:
        """I-2/P13: 多父继承链解析 — BFS 向上展开全部祖先 (父+祖父+…, 44)。

        含环检测 (visited 防无限递归); 返回 [子, 父1, 父2, …, 祖父, …]。
        冲突策略: 子 > 先声明父 (先出现在 parents 列表的父优先级更高)。
        """
        records = {r["name"]: r for r in self._load_records()}
        if name not in records:
            return {"ok": False, "error": f"项目未纳入: {name}", "chain": []}

        #   visited/chain 同步 append, A→B→A 两者长度相等 → 环被误判无环 → 无限展开风险。
        #   改 DFS path 栈: 祖先链上再次遇到路径内节点 = 环 (多父菱形共享祖先不误报)。
        def _has_cycle(cur: str, path: set[str]) -> bool:
            if cur in path:
                return True
            rec = records.get(cur)
            if rec is None:
                return False
            p_list = rec.get("parents") or []
            if not p_list and rec.get("parent"):
                p_list = [rec["parent"]]
            path.add(cur)
            for p in p_list:
                if p and _has_cycle(p, path):
                    return True
            path.remove(cur)
            return False
        if _has_cycle(name, set()):
            return {"ok": False, "error": "继承环检测: 存在循环引用 (44 环检测)", "chain": []}
        chain: list[dict] = []
        visited: set[str] = set()
        # BFS 队列: (name, depth)
        queue: list[tuple[str, int]] = [(name, 0)]
        while queue:
            cur, depth = queue.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            rec = records.get(cur)
            if rec is None:
                continue
            # P13: 读 parents 列表 (fallback 旧 parent 字段)
            p_list = rec.get("parents") or []
            if not p_list and rec.get("parent"):
                p_list = [rec["parent"]]
            chain.append({
                "name": rec["name"], "path": rec.get("path", ""),
                "parents": p_list, "depth": depth,
            })
            for p in p_list:
                if p and p not in visited:
                    queue.append((p, depth + 1))
        # 环已在 DFS path 栈前置检测 (上方) — BFS 展开安全
        return {"ok": True, "chain": chain}

    def remove(self, name: str) -> dict:
        records = self._load_records()
        remaining = [r for r in records if r["name"] != name]
        if len(remaining) == len(records):
            return {"ok": False, "error": f"项目未纳入: {name}"}
        self.store_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in remaining),
            encoding="utf-8",
        )
        profile_file = self.state_dir / f"{name}.json"
        if profile_file.exists():
            profile_file.unlink()
        return {"ok": True, "removed": name}

    def set_parent(self, name: str, parents: str | list[str] | None = None) -> dict:
        """ 2026-08-13 (前端继承设置): 设置/修改项目的父项目 (P13 多父)。

        parents: 新父项目名列表 (可空 = 清空继承)。校验: 父已纳入 / 非自己 /
        设置后无环。原子写 ingested.jsonl (P3-9 tmp→replace)。
        """
        records = self._load_records()
        rec = next((r for r in records if r["name"] == name), None)
        if rec is None:
            return {"ok": False, "error": f"项目未纳入: {name}"}
        # 标准化 parents (去重保序)
        p_list: list[str] = []
        if parents:
            raw = parents if isinstance(parents, list) else [parents]
            for p in raw:
                s = str(p).strip()
                if s and s not in p_list:
                    p_list.append(s)
        existing = {r["name"] for r in records}
        missing = [p for p in p_list if p not in existing]
        if missing:
            return {"ok": False, "error": f"父项目未纳入: {missing}"}
        if name in p_list:
            return {"ok": False, "error": "项目不能继承自己"}
        # 环检测 (DFS, 与 resolve_chain 同逻辑): 临时用新 parents 检查
        temp_map = {r["name"]: r for r in records}
        temp_map[name] = {**rec, "parents": p_list}

        def _cycle(cur: str, path: set[str]) -> bool:
            if cur in path:
                return True
            r = temp_map.get(cur)
            if r is None:
                return False
            ps = r.get("parents") or []
            if not ps and r.get("parent"):
                ps = [r["parent"]]
            path.add(cur)
            for p in ps:
                if p and _cycle(p, path):
                    return True
            path.remove(cur)
            return False

        if _cycle(name, set()):
            return {"ok": False, "error": "继承环检测: 设置后存在循环引用 (44 环检测)"}
        # 更新 + 原子写
        rec["parents"] = p_list
        rec["parent"] = p_list[0] if p_list else ""
        known = set(IngestedProject.__dataclass_fields__)
        self._save_record(IngestedProject(**{k: v for k, v in rec.items() if k in known}))
        return {"ok": True, "name": name, "parents": p_list}


# ═══════════════════════════════════════════════════════
# MemoryManager 懒加载代理 (避免 import 失败拖垮 ingestion)
# ═══════════════════════════════════════════════════════

class MemoryManagerProxy:
    def __init__(self, agent_root: Path):
        self.agent_root = agent_root

    def get(self):
        from src.memory.memory_manager import MemoryManager
        return MemoryManager(base_path=self.agent_root / "memory")


# ═══════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))

    ing = ProjectIngest(root)

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python -m src.server.project_ingest <add|list|chain|remove> [args]")
        print("  add <path> [--name 名字] [--parent 父名]   五步 ingestion 外部项目 (I-1: --parent 继承)")
        print("  list                         列出已纳入项目")
        print("  chain <name>                 解析继承链 (I-2: 子→父→祖父)")
        print("  remove <name>                移除项目档案")
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd == "add" and len(sys.argv) >= 3:
        path = sys.argv[2]
        name = None
        parent = None
        if "--name" in sys.argv:
            name = sys.argv[sys.argv.index("--name") + 1]
        if "--parent" in sys.argv:
            parent = sys.argv[sys.argv.index("--parent") + 1]
        result = ing.add(path, name=name, parent=parent)
        import json as _json
        print(_json.dumps(result, ensure_ascii=False, indent=2))
    elif cmd == "list":
        import json as _json
        print(_json.dumps(ing.list(), ensure_ascii=False, indent=2))
    elif cmd == "chain" and len(sys.argv) >= 3:
        import json as _json
        print(_json.dumps(ing.resolve_chain(sys.argv[2]), ensure_ascii=False, indent=2))
    elif cmd == "remove" and len(sys.argv) >= 3:
        import json as _json
        print(_json.dumps(ing.remove(sys.argv[2]), ensure_ascii=False, indent=2))
    else:
        print("未知命令 (add|list|chain|remove)")
