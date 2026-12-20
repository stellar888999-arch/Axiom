"""项目继承路径作用域 (44 / I-5) — 子项目 agent 只读工具的父路径白名单。

背景: 44 项目继承 — 子项目声明父项目后，可**只读**访问父项目根目录（父是源，子只看不写）。
I-5: agent 只读工具 (file_read/file_tree/code_search) 白名单含祖先路径；
     file_write 仅限子项目自身（父目录写入拒绝）。

本模块把「继承链」解析成「可读根集合」和「本项目根」，供工具层做路径校验:



用法 (工具层):
  from .project_scope import readable_roots, is_within, own_root
  路径 ∈ readable_roots(project) → 允许读; 路径 ∈ own_root(project) → 允许写。

⚠️ 边界: agent→项目绑定经 AgentIdentity.project (I-5)。project 为空 → 框架级 agent，
   不启用继承白名单（保留现有全量访问 — 框架级 agent 是系统的执行主体, 不受项目边界约束）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# ── 继承链 → 路径白名单 ───────────────────────────────

def _ingest() -> Any:
    """懒加载 ProjectIngest（避免 import 失败拖垮工具层）。

    P3-10 (2026-08-06): 曾 ProjectIngest(".") — 换 CWD 启动解析错项目目录。
    """
    from src.server.project_ingest import ProjectIngest
    from src.paths import PROJECT_ROOT
    return ProjectIngest(str(PROJECT_ROOT))


def _resolve_chain(project_name: str) -> list[dict]:
    """解析继承链: [子, 父, 祖父, ...] (最近祖先在后)。失败 → 空链。

    P13-front-2 (2026-08-06 审查修): 曾 ok=False 时返回 [] → is_within([], roots)=True
    → 全放行。现区分"项目未纳入"(全放行, 向后兼容)与"解析失败如环"(仅项目自身根,
    不全放行 — 纳入但解析异常 → 不能信任继承链 → 降级为仅本作用域)。
    """
    try:
        ing = _ingest()
        res = ing.resolve_chain(project_name)
        if res.get("ok"):
            return res["chain"]
        # P13-front-2: 解析失败但项目已纳入 → 返回仅本项目的链 (不全放行)
        err = res.get("error", "")
        if err and "未纳入" not in str(err):
            # 项目已纳入但解析失败 (环/冲突) → 降级为仅项目自身根, 不全放行
            try:
                recs = ing._load_records()  # type: ignore[attr-defined]
                for r in recs:
                    if r.get("name") == project_name:
                        return [{"name": project_name, "path": r.get("path", ""),
                                 "parents": [], "depth": 0}]
            except Exception:
                pass
        return []
    except Exception:
        return []


def readable_roots(project_name: str) -> list[str]:
    """子项目可读根 = 子项目根 + 父链根 (44  继承链传递, 只读)。

    返回归一化绝对路径列表（顺序: 子→父→祖父，最近祖先在后）。
    project_name 空 / 项目未纳入 → [] (不启用白名单)。
    """
    if not project_name:
        return []
    chain = _resolve_chain(project_name)
    roots: list[str] = []
    for rec in chain:
        p = rec.get("path", "")
        if p:
            roots.append(_norm(p))
    return roots


def own_root(project_name: str) -> str:
    """子项目自身根（写只限自身, 44 ）。项目未纳入 → ""。"""
    if not project_name:
        return ""
    chain = _resolve_chain(project_name)
    if not chain:
        return ""
    p = chain[0].get("path", "")
    return _norm(p) if p else ""


def _norm(p: str) -> str:
    """路径归一化绝对化（不 resolve symlink — 目标可能未创建; 只做词法绝对化）。"""
    return str(Path(p).expanduser().resolve())


def is_within(path: str, roots: list[str]) -> bool:
    """path 是否在某根内（含根本身）。roots 空 → True (无白名单, 全放行)。"""
    if not roots:
        return True
    target = _norm(path)
    for r in roots:
        if _same_or_child(target, r):
            return True
    return False


def _same_or_child(path: str, root: str) -> bool:
    """path == root 或是 root 的子路径（词法比较, 防 .. 逃逸 + 大小写兼容）。"""
    p = _norm(path)
    r = _norm(root)
    if os.name == "nt":
        p, r = p.lower(), r.lower()
    if p == r:
        return True
    return p.startswith(r + os.sep)


def scope_status(project_name: str) -> dict:
    """作用域状态（诊断/测试用）: 项目是否启用继承白名单 + 可读根列表。"""
    roots = readable_roots(project_name)
    return {
        "project": project_name,
        "enabled": bool(roots),
        "readable_roots": roots,
        "own_root": own_root(project_name),
    }
