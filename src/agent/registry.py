"""


Q1 混合注册: Static Core（人类才能改）+ Dynamic Worker Pool（Main spawn）+ Temporary Pool（用完即杀）
Q2 三层存储: Template Layer（静态 yaml，models.load_templates）+
             Persistent Registry DB（SQLite 真实状态）+
             Runtime Registry（内存快查缓存）
Q3 Identity 永久 + Instance 变化（Docker Image/Container 类比）
Q4 可见性:   VisibilityPolicy 过滤谁可见谁

checkpoint:  checkpoints/<agent_id>/<ts>.json 原子写（.tmp → rename, 28 S9）
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT
from .models import (
    TRANSITIONS,
    AgentIdentity,
    AgentPool,
    AgentStatus,
    AgentTemplate,
    VisibilityPolicy,
    is_valid_agent_id,
    load_templates,
    next_agent_id,
)


# P3: 相对路径 → 绝对路径 (基于 PROJECT_ROOT), 避免 CWD 漂移
def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


class AgentRegistry:
    """Agent 注册表 — SQLite 持久化 + 内存缓存。

    Args:
        db_path: 持久化 DB（默认 state/agent_registry.db）
        templates: 模板层（默认 config/agent_templates.yaml + 内置）
        visibility: 可见性策略（默认 manager_only + 空 allow）
        checkpoint_root: checkpoint 存储根（默认 checkpoints/）
    """

    def __init__(self, db_path: str | Path = "state/agent_registry.db",
                 templates: dict[str, AgentTemplate] | None = None,
                 visibility: VisibilityPolicy | None = None,
                 # P11-1 (2026-08-06 审查修): 曾默认 "checkpoints" — daemon 传
                 #   state/checkpoints, 两套根并存。现统一 state/checkpoints。
                 checkpoint_root: str | Path = "state/checkpoints"):
        # P3: 相对路径 → PROJECT_ROOT 派生 (47 §跨切面2: CWD 系统性脆弱)
        self.db_path = _resolve(db_path)
        self.checkpoint_root = _resolve(checkpoint_root)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.templates = templates if templates is not None else load_templates()
        self.visibility = visibility or VisibilityPolicy()
        # R7/R9 (2026-08-06): RLock — _register 持锁内再调 _persist (重入), 且 _persist
        #   的 cache 写入也纳入锁区 (曾 Lock 非重入 + cache 写锁外 → 并发 spawn 重复 ID
        #   竞态 + delete_agent 与 _persist 竞态复活)。
        self._lock = threading.RLock()
        self._cache: dict[str, AgentIdentity] = {}
        self._init_db()
        self._load_cache()

    # ── DB ────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    id TEXT PRIMARY KEY,
                    template_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    capabilities TEXT NOT NULL DEFAULT '[]',
                    pool TEXT NOT NULL DEFAULT 'worker',
                    manager_id TEXT NOT NULL DEFAULT 'main',
                    status TEXT NOT NULL DEFAULT 'created',
                    memory_id TEXT,
                    model_hint TEXT NOT NULL DEFAULT 'flash',
                    created_time TEXT NOT NULL,
                    last_active TEXT NOT NULL,
                    wake_at TEXT,
                    timer_event_id TEXT
                )
                """
            )
            # I-5 (44): project 列 — 旧库 ALTER 迁移 (新增列, 默认空 = 框架级)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(agents)").fetchall()}
            if "project" not in cols:
                conn.execute("ALTER TABLE agents ADD COLUMN project TEXT NOT NULL DEFAULT ''")
            conn.commit()

    def _load_cache(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM agents").fetchall()
        for row in rows:
            self._cache[row["id"]] = AgentIdentity.from_row(dict(row))

    def reload(self, skip_tokens: bool = False) -> None:
        """从 DB merge 到 cache — 跨进程可见性 (daemon spawn 后 api_server 需刷新)。

        M6 (2026-08-06): 改为 merge (非整体替换) — 曾 `self._cache = fresh` 整体替换,
        daemon 在 reload 后写入的新 agent 被 api_server 的旧快照覆盖 → 幽灵复活/状态回退。
        现在只 update/add, 不删除 cache 中 DB 里没有的条目 (可能是本进程刚写入尚未被对方 reload 看到的)。
        M7: skip_tokens=True 跳过 token 回填 — _reap_terminated 高频调用时避免对全量 agent
        重复 issue_token (幂等但无意义的 JSON 读写)。
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM agents").fetchall()
        # M6: merge — update existing + add new, never remove
        for row in rows:
            agent = AgentIdentity.from_row(dict(row))
            self._cache[agent.id] = agent
        # S8 (2026-08-05): 存量 agent 回填 per-agent token (曾只对新注册签, 已有 main_1 等无 token)
        if not skip_tokens:
            try:
                from .tokens import issue_token
                for aid in list(self._cache.keys()):
                    issue_token(aid)
            except Exception:
                pass

    def _persist(self, agent: AgentIdentity) -> None:
        row = agent.to_row()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agents (id, template_id, name, role, capabilities, pool,
                                    manager_id, status, memory_id, model_hint,
                                    created_time, last_active, wake_at, timer_event_id, project)
                VALUES (:id, :template_id, :name, :role, :capabilities, :pool,
                        :manager_id, :status, :memory_id, :model_hint,
                        :created_time, :last_active, :wake_at, :timer_event_id, :project)
                ON CONFLICT(id) DO UPDATE SET
                    template_id=:template_id, name=:name, role=:role,
                    capabilities=:capabilities, pool=:pool, manager_id=:manager_id,
                    status=:status, memory_id=:memory_id, model_hint=:model_hint,
                    last_active=:last_active, wake_at=:wake_at, timer_event_id=:timer_event_id,
                    project=:project
                """,
                row,
            )
            conn.commit()
            # R9 (2026-08-06): cache 写入移进锁区 — 曾锁外写 cache, delete_agent 锁内删
            #   DB+cache 后, _persist 把已删 agent 写回 cache → 下次 UPSERT 复活。
            self._cache[agent.id] = agent



    def register_core(self, template_id: str, name: str,
                      manager_id: str = "main", project: str = "") -> AgentIdentity:
        """Static Core 注册 — 人类才能改。模板必须是 static_core 池。"""
        tpl = self._template(template_id, expect_pool=AgentPool.STATIC_CORE)
        return self._register(tpl, name, manager_id, project=project)

    def spawn_worker(self, template_id: str, name: str,
                     manager_id: str = "main", project: str = "") -> AgentIdentity:
        """Dynamic Worker Pool — Main spawn，长期任务。"""
        tpl = self._template(template_id, expect_pool=AgentPool.WORKER)
        return self._register(tpl, name, manager_id, project=project)

    def spawn_temporary(self, template_id: str, name: str,
                        manager_id: str = "main", project: str = "") -> AgentIdentity:
        """Temporary Instance Pool — 用完即杀（评审小组 23 ）。"""
        tpl = self._template(template_id, expect_pool=AgentPool.WORKER)
        return self._register(tpl, name, manager_id, pool=AgentPool.TEMPORARY, project=project)

    def _register(self, tpl: AgentTemplate, name: str, manager_id: str,
                  pool: AgentPool | None = None, project: str = "") -> AgentIdentity:
        # R7 (2026-08-06): 整体加锁 — 曾 next_agent_id(cache) 到 _persist 之间无同步,
        #   并发 spawn 拿到同一 ID, 第二个 ON CONFLICT DO UPDATE 静默覆盖第一个。
        # 49 D: 跨进程锁 — daemon(AgentThreadPool) 与 api_server(HTTP) 同时 spawn
        #   走同一 next_agent_id + _persist, 进程内锁不跨进程 → FileLock 防 id 冲突。
        # D-2 (2026-08-06 审查修): FileLock 内 reload cache — 曾 next_agent_id 用本进程
        #   内存缓存, 另一进程刚写入的 agent 不可见 → 两个进程生成同一 ID → 第二个
        #   ON CONFLICT DO UPDATE 覆盖第一个。现锁内重读 DB 再生成 ID。
        from src.concurrency.file_lock import FileLock
        with FileLock(self.db_path), self._lock:
            # D-2: 锁内从 DB 重载 → 看到另一进程刚写入的 agent → ID 不碰撞
            with self._connect() as conn:
                rows = conn.execute("SELECT id FROM agents").fetchall()
            existing_ids = {r["id"] for r in rows} | set(self._cache.keys())
            # 53_AGENT_ID_REFACTOR (2026-08-14): 自描述 id — 项目实例 role@project /
            # 全局 worker role:g / 临时实例 role:uuid8 (替代 role_N 递增序号)
            agent_id = next_agent_id(tpl.template_id, existing_ids,
                                     project=project,
                                     temporary=(pool is AgentPool.TEMPORARY))
            agent = AgentIdentity(
                id=agent_id,
                template_id=tpl.template_id,
                name=name,
                role=tpl.role,
                capabilities=list(tpl.capabilities),
                pool=pool or tpl.pool,
                manager_id=manager_id,
                status=AgentStatus.CREATED,
                model_hint=tpl.model_hint,
                project=project,
            )
            self._persist(agent)
            # S8 (2026-08-05): per-agent token — 每个 agent 独立凭据 (会话身份), 替代单系统 token
            try:
                from .tokens import issue_token
                issue_token(agent_id)
            except Exception:
                pass  # token 签发失败不阻塞注册 (安全弱化, 不致命)
        return agent



    def transition(self, agent_id: str, new_status: AgentStatus,
                   *, wake_at: str | None = None,
                   timer_event_id: str | None = None,
                   checkpoint: dict[str, Any] | None = None) -> AgentIdentity:
        """状态迁移（严格校验）+ 可选 checkpoint 落盘。


        running/paused→ready 前可落 checkpoint（恢复协议前置）。
        """
        agent = self.get(agent_id)
        if agent is None:
            raise KeyError(f"agent 不存在: {agent_id}")
        if not is_valid_agent_id(agent_id):
            raise ValueError(f"非法 agent id: {agent_id!r}")

        if not self._in_transitions(agent.status, new_status):
            raise ValueError(
                f"非法迁移 {agent.status.value} → {new_status.value}（21  Q1 五态: "
                f"{[s.value for s in TRANSITIONS[agent.status]]}）")


        if checkpoint is not None and agent.status == AgentStatus.RUNNING \
                and new_status in (AgentStatus.PAUSED, AgentStatus.WAITING):
            self.save_checkpoint(agent_id, checkpoint)

        now = __import__("datetime").datetime.now().isoformat(timespec="seconds")
        agent.status = new_status
        agent.last_active = now

        if new_status == AgentStatus.WAITING:
            agent.wake_at = wake_at
            agent.timer_event_id = timer_event_id
        else:
            agent.wake_at = None
            agent.timer_event_id = None
        self._persist(agent)
        return agent

    @staticmethod
    def _in_transitions(src: AgentStatus, dst: AgentStatus) -> bool:
        return dst in TRANSITIONS.get(src, set())

    def set_timer(self, agent_id: str, wake_at: str, timer_event_id: str) -> AgentIdentity:
        """登记/对账 timer（21  Q1: waiting 时 wake_at 冗余存 Agent 表 + timer_event_id 指向 AGENT_SLEEP 事件）。

        恢复时先读 Agent 表拿到 wake_at，再对账 events 表找完整 check_cmd (S8)。
        """
        agent = self.get(agent_id)
        if agent is None:
            raise KeyError(f"agent 不存在: {agent_id}")
        agent.wake_at = wake_at
        agent.timer_event_id = timer_event_id
        self._persist(agent)
        return agent

    # ── 查询 ──────────────────────────────────────────────

    def get(self, agent_id: str) -> AgentIdentity | None:
        return self._cache.get(agent_id)

    def list_agents(self, status: AgentStatus | None = None,
                    pool: AgentPool | None = None,
                    hide_terminated: bool = False) -> list[AgentIdentity]:
        """查询 agent 列表。

        hide_terminated (B5, 2026-08-06): True 时过滤掉 TERMINATED 死 agent —
        `/api/agent/list` 默认隐藏 (前端不需要看历史残渣)。内部调用保持默认 False
        不改变既有语义 (runtime/review/group_bus 等按需自行过滤)。
        """
        agents = list(self._cache.values())
        if hide_terminated:
            agents = [a for a in agents if a.status != AgentStatus.TERMINATED]
        if status is not None:
            agents = [a for a in agents if a.status == status]
        if pool is not None:
            agents = [a for a in agents if a.pool == pool]
        return agents

    def delete_agent(self, agent_id: str, force: bool = False) -> bool:
        """物理删除 agent (B5, 2026-08-06) — cache + DB + token + checkpoint 目录全清。

        默认仅允许删除已 TERMINATED 的 agent: 活跃 (ready/running 等) 的必须先走
        transition(TERMINATED) 再删, 避免跳过 K 终止语义 (协作依赖断裂通知等)。
        force=True (合规清理脚本用): 跳过终止检查直接删 (2026-08-04 cleanup_agents 语义)。
        返回 False = 不存在; 抛 ValueError = 未终止且非 force。
        """
        with self._lock:
            agent = self._cache.get(agent_id)
            if agent is None:
                return False
            if not force and agent.status != AgentStatus.TERMINATED:
                raise ValueError(
                    f"agent {agent_id} 未终止 (status={agent.status.value}) — 先 terminate 再删")
            with self._connect() as conn:
                conn.execute("DELETE FROM agents WHERE id=?", (agent_id,))
                conn.commit()
            self._cache.pop(agent_id, None)
        # 清理 per-agent token + checkpoint 目录 (尽力而为, 失败不阻塞主流程)
        try:
            from .tokens import revoke_token
            revoke_token(agent_id)
        except Exception:
            pass
        try:
            cp_dir = self.checkpoint_root / self._cp_dir(agent_id)
            if cp_dir.exists():
                import shutil
                shutil.rmtree(cp_dir, ignore_errors=True)
        except Exception:
            pass
        return True



    def resolve_capability(self, capability: str,
                           viewer_id: str = "main") -> list[AgentIdentity]:
        """按 capability + VisibilityPolicy 找匹配 agent（谁有这能力谁接）。"""
        candidates = [a for a in self._cache.values()
                      if capability in a.capabilities
                      and a.status in (AgentStatus.READY, AgentStatus.RUNNING)]
        return self.visibility.filter(viewer_id, candidates)

    def can_route_to(self, target_id: str, viewer_id: str) -> bool:
        """target 直连前先过 VisibilityPolicy（21  Q4 权限过滤）。"""
        target = self.get(target_id)
        return target is not None and self.visibility.can_see(viewer_id, target)



    @staticmethod
    def _cp_dir(agent_id: str) -> Path:
        """ 53_AGENT_ID_REFACTOR (2026-08-14): 新 id 含 ':' (role:g / role:uuid) —
        Windows 文件系统非法字符 → checkpoint 目录名编码 ':' → '_'。
        ('@' 在 Windows 文件名合法, 保留可读性。)
        """
        return Path(str(agent_id).replace(":", "_"))

    def save_checkpoint(self, agent_id: str, content: dict[str, Any]) -> Path:
        """原子写 checkpoint: 先写 .tmp 再 rename（断电不留损坏文件, S9）。

        P11: 附加环境 fingerprint（code+config+data 三段 SHA256），加载时检测 stale。
        """
        agent = self.get(agent_id)
        if agent is None:
            raise KeyError(f"agent 不存在: {agent_id}")
        agent_dir = self.checkpoint_root / self._cp_dir(agent_id)
        agent_dir.mkdir(parents=True, exist_ok=True)
        if "agent_id" not in content:
            content["agent_id"] = agent_id
        if "ts" not in content:
            content["ts"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
        # P11: 附加 fingerprint
        if "_fp" not in content:
            try:
                from src.repro.fingerprint import fingerprint
                content["_fp"] = fingerprint()
            except Exception:
                content["_fp"] = ""
        ts_slug = content["ts"].replace(":", "-").replace("T", "_")
        target = agent_dir / f"{ts_slug}.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    def load_checkpoint(self, agent_id: str, ts: str | None = None) -> dict[str, Any] | None:
        """读最新（或指定 ts）checkpoint。无则返回 None。

        P11: 附 stale 标记 — fingerprint 不匹配时 content['_stale'] = True。
        """
        agent_dir = self.checkpoint_root / self._cp_dir(agent_id)
        if not agent_dir.exists():
            return None
        files = sorted(agent_dir.glob("*.json"))
        if not files:
            return None
        path = next((f for f in files if ts and ts.replace(":", "-").replace("T", "_") in f.stem), None)
        if path is None:
            path = files[-1]
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            # P11: 检测 stale
            saved_fp = content.get("_fp", "")
            if saved_fp:
                try:
                    from src.repro.fingerprint import check_stale
                    content["_stale"] = check_stale(saved_fp)
                except Exception:
                    content["_stale"] = False
            return content
        except (json.JSONDecodeError, OSError):
            return None

    def list_checkpoints(self, agent_id: str) -> list[Path]:
        agent_dir = self.checkpoint_root / self._cp_dir(agent_id)
        return sorted(agent_dir.glob("*.json")) if agent_dir.exists() else []

    # ── 维护 ──────────────────────────────────────────────

    def cleanup_temporary(self) -> int:
        """Temporary Pool 清理 — 评审小组用完即杀 (23 )。终止并回收。"""
        terminated = 0
        for agent in self.list_agents(pool=AgentPool.TEMPORARY):
            if agent.status != AgentStatus.TERMINATED:
                try:
                    self.transition(agent.id, AgentStatus.TERMINATED)
                    terminated += 1
                except ValueError:
                    continue
        return terminated

    def set_manager(self, agent_id: str, manager_id: str) -> bool:
        """ (2026-08-10): 更新 agent 的 manager 归属 (项目 main 自管理)。

        项目隔离: 项目 main 是项目内最高层 — manager_id 设为自己 (自治顶层),
        不挂在全局 main 下 (避免 Agent 树 main 嵌套 main)。幂等; 不存在 → False。
        """
        with self._lock:
            ag = self._cache.get(agent_id)
            if ag is None:
                return False
            ag.manager_id = manager_id
            self._persist(ag)
        return True

    def set_model_hint(self, agent_id: str, hint: str) -> bool:
        """修正 agent 模型档位 (39  固定角色固定模型 — 与模板规定对齐, 2026-08-04)。"""
        agent = self.get(agent_id)
        if agent is None:
            return False
        agent.model_hint = hint
        self._persist(agent)
        return True

    def stats(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        pools: dict[str, int] = {}
        for a in self._cache.values():
            statuses[a.status.value] = statuses.get(a.status.value, 0) + 1
            pools[a.pool.value] = pools.get(a.pool.value, 0) + 1
        return {"total": len(self._cache), "by_status": statuses, "by_pool": pools}

    def _template(self, template_id: str,
                  expect_pool: AgentPool | None = None) -> AgentTemplate:
        tpl = self.templates.get(template_id)
        if tpl is None:
            raise KeyError(f"未知 agent 模板: {template_id}")
        if expect_pool is not None and tpl.pool != expect_pool:
            raise ValueError(
                f"模板 {template_id} 属于 {tpl.pool.value} 池，"
                f"不能用 {expect_pool.value} 注册（21  Q1 三池分离）")
        return tpl
