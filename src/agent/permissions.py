"""


来源: config/permissions.yaml（每 agent_type 一行）。新增管理层 = 加一行配置，零代码。
与 29 capability 路由（Registry resolve）互补: 本矩阵管"谁有权 spawn / 直接使用"，



  1. 委托子集 — worker 权限 ⊆ 生成者；spawn 的模板必须在生成者的 spawn 白名单里。
  2. main 硬约束 — main 持有全部可委托，但"可直接使用"白名单 = 只读命令 + git commit + 协调；
     其余权限仅可委托，直接用被系统拒绝。
  3. worker 不能 spawn — 没有 spawn 白名单的角色 spawn 请求一律拒绝。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


DEFAULT_PERMISSIONS: dict[str, dict[str, Any]] = {
    # 内置兜底（yaml 缺失时）— 与 config/permissions.yaml 等价 (42 P1-4: direct_use = 真实工具名)
    "main": {"spawn": ["planner", "memory_manager", "research", "coding", "experiment"],
             "direct_use": ["file_read", "file_tree", "doc_read", "code_search", "dataset_inspect",
                            "gpu_monitor", "metric_summary", "git", "visual_analyze"],
             "network": "all", "file_scope": "read_project, write_collab_archive"},
    "planner": {"spawn": [], "direct_use": ["file_read", "file_tree", "doc_read", "code_search",
                                            "dataset_inspect", "metric_summary", "visual_analyze"],
                "network": "none", "file_scope": "read_project"},
    "memory_manager": {"spawn": ["archiver"], "direct_use": ["kb_write", "file_read", "file_tree", "doc_read"],
                       "network": "none", "file_scope": "memory, kb"},
    "research": {"spawn": ["sub_research"],
                 "direct_use": ["file_read", "file_tree", "doc_read", "paper", "web_search",
                                "metric_summary", "code_search", "visual_analyze"],
                 "network": "academic, web", "file_scope": "read_project, research_kb"},
    "coding": {"spawn": [], "direct_use": ["shell", "python", "codex_exec", "file_read", "file_tree",
                                           "file_write", "git", "web_search", "code_search"],
               "network": "web", "file_scope": "worktree"},
    "experiment": {"spawn": [], "direct_use": ["gpu_monitor", "metric_summary", "train",
                                               "job_launch", "wandb", "file_read", "file_tree", "web_search"],
                   "network": "wandb, web", "file_scope": "checkpoint, logs, experiment_state"},
    "archiver": {"spawn": [], "direct_use": ["file_read", "file_tree", "doc_read"],
                 "network": "none", "file_scope": "memory_read"},
    "sub_research": {"spawn": [], "direct_use": ["file_read", "file_tree", "doc_read", "paper"],
                     "network": "academic_subset", "file_scope": "read_project"},
}


# T7-1 (2026-08-06 审查修): 模块级共享临时授权表 — 曾 PermissionMatrix() 每次新建实例,
#   grant/temporary/revoke 操作随实例销毁 → 授权永不到达 can_direct_use 执行路径。
#   现: 模块级单例, 所有 PermissionMatrix 实例共享同一 _temporary。
_shared_temporary: dict[str, tuple[float, set[str]]] = {}


class PermissionMatrix:
    """权限矩阵 — 从 config/permissions.yaml 加载（YAML 缺失回落内置默认）。

    T7: 动态权限提升 — 临时授权表 (agent_id → {tool_set, expiry})，
        模块级共享，每任务临时授权，过期自动回收。can_direct_use 先查临时表再查静态白名单。
    """

    def __init__(self, path: str | Path | None = None):
        if path:
            self.path = Path(path)
        else:
            from src.paths import PROJECT_ROOT
            self.path = PROJECT_ROOT / "config/permissions.yaml"
        self._rows = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        rows = {k: dict(v) for k, v in DEFAULT_PERMISSIONS.items()}
        if not self.path.exists():
            return rows
        try:
            import yaml
            with open(self.path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except Exception:
            return rows
        if not isinstance(data, dict):
            return rows
        for role, cfg in data.items():
            if isinstance(cfg, dict):
                rows[role] = cfg
        return rows

    def get(self, role: str) -> dict[str, Any]:
        return self._rows.get(role, {"spawn": [], "direct_use": [], "network": "none",
                                     "file_scope": ""})



    def can_spawn(self, manager_role: str, worker_template: str) -> bool:
        """生成者能否 spawn 该 worker 模板 — 委托子集 ⊆ 生成者白名单。

        main 例外: main 能 spawn 全部下级（根持全部可委托）。worker 无 spawn 白名单 → 拒绝。
        """
        if manager_role == "main":
            return True
        spawn_list = self.get(manager_role).get("spawn", [])
        return worker_template in spawn_list

    def can_direct_use(self, role_or_agent_id: str, capability: str) -> bool:
        """角色/agent 能否直接使用某能力（不在白名单 → 系统拒绝）。

        T7: 先查动态临时授权（模块级共享表，含过期检查），再查静态角色白名单。
        T7-2: 临时表同时按 agent_id 和 template_id 双键存储 → 无论调用方传哪个都能命中。

        """
        # T7: 动态授权优先（lazily 清理过期）
        entry = _shared_temporary.get(role_or_agent_id)
        if entry is not None:
            expiry, tools = entry
            if time.time() < expiry:
                if capability in tools:
                    return True
            else:
                # 过期 → 惰性清理
                _shared_temporary.pop(role_or_agent_id, None)
        # 静态白名单
        return capability in self.get(role_or_agent_id).get("direct_use", [])

    def can_control(self, caller_agent_id: str, target_agent: Any) -> bool:
        """跨 Group 控制校验 (01  + 41 §L4 + 39 , 软件强制)。

        控制事件 (delegate_task / spawn) 发往 Group Worker 时, caller 必须是该 worker 的

        发往 Group Manager (无 manager_id) → 放行 (跨 Group 也只准发给 Manager)。

        target_agent: registry 解析出的目标 agent (带 manager_id); None (目标不存在)
            → 放行 (交给 System Bus _enforce_cross_group 兜底/孤儿清理)。


        (调用方在 executor 解析, 见 _collab_delegate_task)。
        """
        if target_agent is None:
            return True
        manager_id = getattr(target_agent, "manager_id", None)
        if not manager_id:
            return True  # 目标是 Group Manager (根) → 可发
        return caller_agent_id == manager_id

    def spawn_allowlist(self, role: str) -> list[str]:
        """该角色可 spawn 的模板清单（供编排器展示/校验）。"""
        return self.get(role).get("spawn", [])

    def rows(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self._rows.items()}

    # ── T7: 动态权限提升 ──────────────────────────────────

    def grant_temporary(self, agent_id: str, tools: list[str], ttl_s: int) -> dict:
        """临时授权: agent_id 在 ttl_s 秒内可调用 tools 列表中的工具。

        T7-2: 同时以 template_id (role) 为键存储副本 — api_server 的 can_direct_use 用
        模板 ID 查 (如 "research"), agent_id 用实例 ID 查 (如 "research_1"), 双键统一命中。

        Returns: {agent_id, tools, expires_at, ttl_s}
        """
        if not agent_id or not tools:
            return {"error": "agent_id + tools 必填", "granted": False}
        if not (1 <= ttl_s <= 3600):
            return {"error": "ttl_s 需在 1-3600", "granted": False}
        expiry = time.time() + ttl_s
        tool_set = set(tools)
        _shared_temporary[agent_id] = (expiry, tool_set)
        # T7-2: 同时以 template_id/role 存储 — 解析 agent 取 template_id
        try:
            from src.server.api_server import get_agent_registry
            agent = get_agent_registry().get(agent_id)
            if agent is not None:
                role = getattr(agent, "template_id", "")
                if role and role != agent_id:
                    _shared_temporary[role] = (expiry, tool_set)
        except Exception:
            pass
        return {
            "agent_id": agent_id, "tools": tools,
            "expires_at": expiry, "ttl_s": ttl_s, "granted": True,
        }

    def revoke_temporary(self, agent_id: str) -> dict:
        """撤销 agent_id 的全部临时授权。"""
        existed = agent_id in _shared_temporary
        _shared_temporary.pop(agent_id, None)
        # 也清 role 键
        try:
            from src.server.api_server import get_agent_registry
            agent = get_agent_registry().get(agent_id)
            if agent is not None:
                role = getattr(agent, "template_id", "")
                if role and role != agent_id:
                    _shared_temporary.pop(role, None)
        except Exception:
            pass
        return {"agent_id": agent_id, "revoked": existed}

    def list_temporary(self) -> list[dict]:
        """列出当前有效的临时授权 (惰性清理过期)。"""
        now = time.time()
        active = []
        expired = []
        for agent_id, (expiry, tools) in list(_shared_temporary.items()):
            if now < expiry:
                active.append({
                    "agent_id": agent_id, "tools": sorted(tools),
                    "expires_at": expiry, "remaining_s": round(expiry - now, 0),
                })
            else:
                expired.append(agent_id)
        for agent_id in expired:
            _shared_temporary.pop(agent_id, None)
        return active
