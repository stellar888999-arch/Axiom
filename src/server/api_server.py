"""
B1+B2 — Python HTTP API Server

为前端面板 (MemoryPanel / TaskPanel / ExperimentPanel) 提供 REST API。
使用 Python 标准库 http.server — 零外部依赖。

端点:
  GET  /api/memory/list?project=<path>     → Memory 条目列表
  GET  /api/memory/stats?project=<path>    → Memory 统计
  POST /api/memory/save                    → 保存新 Memory
  DELETE /api/memory/<id>                  → 删除 Memory
  GET  /api/task/list?project=<path>       → Task 列表
  GET  /api/task/stats?project=<path>      → Task 统计
  POST /api/task/<id>/cancel               → 取消 Task
  POST /api/task/<id>/retry                → 重试 Task
  GET  /api/experiment/list?project=<path> → 实验列表
  GET  /api/agent/list                     → Agent Registry 列表 (五态/池/能力)
  ── N9 v2.0 Interaction Layer API (2026-08-05) ──
  POST /api/v2/messages                    → 人发消息 (human_request → System Bus)
  GET  /api/v2/groups                      → Group 列表 (一个 Group = 一个对话视图)
  GET  /api/v2/events?group=&after=&limit= → Group 事件流查询
  GET  /api/v2/events/stream?group=        → SSE 推送 StandardEvent 流
  POST /api/v2/events                      → 通用 StandardEvent 发布 (带 token)

启动: python src/server/api_server.py [--port 8765]
"""

from __future__ import annotations

import base64
import codecs
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, parse_qs

# 项目根路径
PROJECT_ROOT = Path(__file__).parent.parent.parent

# C3 (2026-08-06): wallpaper 只转发真实图片 + 大小上限 — 曾任意文件读取 (窃 .env / tokens)
_WALLPAPER_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".ico"})
_WALLPAPER_MAX_BYTES = 10 * 1024 * 1024  # 10MB

# C2 (2026-08-06): CORS 白名单 — 只授权本地前端 origin
_LOCAL_ORIGIN_HOSTS = frozenset({"127.0.0.1", "localhost"})

# H2 (2026-08-06): 请求体大小上限 (10MB) — 防内存 DoS
_MAX_BODY_BYTES = 10 * 1024 * 1024

# H4 (2026-08-06): SSE 连接上限 — 每连接一线程永不超时, 无限连接 = 线程 DoS
_SSE_LOCK = threading.Lock()
_SSE_ACTIVE = 0
_SSE_MAX_CONNECTIONS = 16


def _sse_enter() -> bool:
    global _SSE_ACTIVE
    with _SSE_LOCK:
        if _SSE_ACTIVE >= _SSE_MAX_CONNECTIONS:
            return False
        _SSE_ACTIVE += 1
        return True


def _sse_leave() -> None:
    global _SSE_ACTIVE
    with _SSE_LOCK:
        _SSE_ACTIVE = max(0, _SSE_ACTIVE - 1)


_state_fp_lock = threading.Lock()
_state_fp_cache: dict = {"t": 0.0, "fp": ""}


def _state_fingerprint() -> str:
    """S6 (2026-08-05): 状态指纹 — 前端 SSE 订阅用, 检测底层 state 变化。

    轮询各数据源的 mtime/大小/条目数 (daemon 跨进程写入), 指纹变化 → 推送 changed。
    覆盖: 事件库 / agent registry / collab_state 目录 / memory 目录 / tasks.json。
    T1 (2026-08-06): 1s 缓存 — 曾每个 SSE 连接每秒 rglob("*.json") (memory 全扫),
        N 个连接 → N 倍 CPU 放大。现在共享一次计算结果。
    """
    now = time.monotonic()
    with _state_fp_lock:
        if now - _state_fp_cache["t"] < 1.0:
            return _state_fp_cache["fp"]
    fp = _compute_state_fingerprint()
    with _state_fp_lock:
        _state_fp_cache["t"] = now
        _state_fp_cache["fp"] = fp
    return fp


def _compute_state_fingerprint() -> str:
    parts: list[str] = []
    files = [
        Path(PROJECT_ROOT) / "state" / "event_bus.db",
        Path(PROJECT_ROOT) / "state" / "agent_registry.db",
        Path(PROJECT_ROOT) / "state" / "tasks.json",
    ]
    for p in files:
        try:
            if p.exists():
                st = p.stat()
                parts.append(f"{p.name}:{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            pass
    for name, sub in (("collab", "state/collab_state"), ("memory", "memory")):
        base = Path(PROJECT_ROOT) / sub
        try:
            if base.exists():
                js = sorted(base.rglob("*.json")) if name == "memory" else sorted(base.glob("*.json"))
                newest = max((f.stat().st_mtime_ns for f in js), default=0)
                parts.append(f"{name}:{len(js)}:{newest}")
        except OSError:
            pass
    return "|".join(parts)

# 加载 root/.env (MIMO_API_KEY 等) — 需项目根在 sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
try:
    from src.env_loader import load_env as _load_env

    _load_env(PROJECT_ROOT)
except Exception as e:  # noqa: BLE001
    print(f"[api_server] .env load failed: {e}", file=sys.stderr)


# 放 sys.path 就绪后: 直接 `python src/server/api_server.py` 也能 import 到 src.*
from src.interaction.protocol import EventType as ProtoType, StandardEvent, from_bus_event
from src.daemon import ISOLATED_TEMPLATES

# ═══════════════════════════════════════════════════════
# Data Adapters (bridge to Python backend)
# ═══════════════════════════════════════════════════════

class MemoryAdapter:
    """Memory 数据适配器 — 桥接 memory_manager.py"""

    def __init__(self, base_dir: str | Path | None = None):
        """base_dir: 记忆根目录 (默认 PROJECT_ROOT/memory) — P3 (2026-08-06):
        测试可注入 tmp_path 隔离, 不依赖生产 memory/ 状态。"""
        self.memory_dir = Path(base_dir) if base_dir else PROJECT_ROOT / "memory"

    def list_entries(self, project: str = "", level: int | None = None,
                     search: str = "", limit: int = 200, offset: int = 0) -> list[dict]:
        entries = []
        try:
            project = _sanitize_project(project)  # C6: 路径穿越防护
        except ValueError:
            return entries  # 非法 project → 空结果 (不 500)
        mem_dir = Path(project) / "memory" if project else self.memory_dir
        if not mem_dir.exists():
            return entries

        for f in mem_dir.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if level is not None and data.get("level") != level:
                    continue
                if search:
                    q = search.lower()
                    text = f"{data.get('title','')} {data.get('content','')}"
                    if q not in text.lower():
                        continue
                # 标准化字段
                entries.append({
                    "id": data.get("id", f.stem),
                    "title": data.get("title", ""),
                    "content": data.get("content", ""),
                    "level": data.get("level", 1) if isinstance(data.get("level"), int) else 1,
                    "tags": data.get("tags", []),
                    "created_at": data.get("created_at", ""),
                    "updated_at": data.get("updated_at", ""),
                    "source_session": data.get("source_session", ""),
                    "confidence": data.get("confidence"),
                })
            except (json.JSONDecodeError, OSError):
                continue

        entries.sort(key=lambda e: e["updated_at"], reverse=True)
        return entries[offset:offset + limit]

    def stats(self, project: str = "") -> dict:
        entries = self.list_entries(project, limit=99999)
        by_level: dict[int, int] = {}
        by_tag: dict[str, int] = {}
        for e in entries:
            lvl = e["level"]
            by_level[lvl] = by_level.get(lvl, 0) + 1
            for tag in e["tags"]:
                by_tag[tag] = by_tag.get(tag, 0) + 1
        return {"total": len(entries), "by_level": by_level, "by_tag": by_tag}

    def save(self, project: str, title: str, content: str,
             level: int = 1, tags: list[str] | None = None) -> dict:
        import uuid
        entry_id = str(uuid.uuid4())[:8]
        now = datetime.now().isoformat()
        entry = {
            "id": entry_id, "title": title, "content": content,
            "level": level, "tags": tags or [],
            "created_at": now, "updated_at": now,
            "source_session": f"api-{now[:10]}", "confidence": 0.5,
        }
        try:
            project = _sanitize_project(project)  # C6: 写路径也防穿越
        except ValueError:
            raise ValueError("非法 project (C6 路径穿越防护)")
        mem_dir = Path(project) / "memory" if project else self.memory_dir
        mem_dir.mkdir(parents=True, exist_ok=True)
        # P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃损坏记忆。
        path = mem_dir / f"{entry_id}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return entry

    def delete(self, entry_id: str, project: str = "") -> bool:
        try:
            project = _sanitize_project(project)  # C6: 删路径也防穿越
        except ValueError:
            return False
        mem_dir = Path(project) / "memory" if project else self.memory_dir
        target = mem_dir / f"{entry_id}.json"
        if target.exists():
            target.unlink()
            return True
        return False


# 任务状态归一化 — TaskManager 命名 → 显示层命名
# (created→pending, completed→done；paused 保留)
_TASK_STATUS_MAP = {"created": "pending", "completed": "done"}
_TASK_ORDER = ["running", "pending", "paused", "failed", "done", "cancelled"]


class TaskAdapter:
    """Task 数据适配器 — 桥接 task_manager.py

    兼容两种 tasks.json 格式:
      - TaskManager 格式: {task_id: {"state": "...", ...}}  (src/task_manager/)
      - API 格式:         [{"status": "...", ...}]
    状态归一化: created→pending, completed→done
    """

    def __init__(self):
        self.tasks_dir = PROJECT_ROOT / "tasks"

    def _find_tasks_file(self, project: str = "") -> Path:
        """定位 tasks.json — 兼容 tasks/tasks.json 与 memory/core/tasks.json"""
        try:
            project = _sanitize_project(project)  # C6: 路径穿越防护
        except ValueError:
            project = ""
        if project:
            candidates = [
                Path(project) / "tasks" / "tasks.json",
                Path(project) / "memory" / "core" / "tasks.json",
            ]
            for c in candidates:
                if c.exists():
                    return c
            return candidates[0]
        for c in [self.tasks_dir / "tasks.json",
                  PROJECT_ROOT / "memory" / "core" / "tasks.json"]:
            if c.exists():
                return c
        return self.tasks_dir / "tasks.json"

    @staticmethod
    def _extract_tasks(data: Any) -> list[dict]:
        """把 dict/list 两种格式归一化为 list[dict]，字段统一为 status"""
        out = []
        if isinstance(data, dict):
            # TaskManager 格式: {task_id: {"state": ...}}
            for tid, t in data.items():
                if isinstance(t, dict):
                    item = dict(t)
                    item.setdefault("id", tid)
                    if "status" not in item and "state" in item:
                        item["status"] = item.pop("state")
                    out.append(item)
        elif isinstance(data, list):
            out = [t for t in data if isinstance(t, dict)]
        return out

    @staticmethod
    def _normalize_status(status: str) -> str:
        return _TASK_STATUS_MAP.get(status, status)

    def list_tasks(self, project: str = "", status: str = "",
                   priority: str = "") -> list[dict]:
        tasks_file = self._find_tasks_file(project)
        if not tasks_file.exists():
            return []
        try:
            data = json.loads(tasks_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

        tasks = self._extract_tasks(data)
        # 状态归一化 (created→pending, completed→done)
        for t in tasks:
            t["status"] = self._normalize_status(t.get("status", "pending"))

        if status:
            tasks = [t for t in tasks if t.get("status") == status]
        if priority:
            tasks = [t for t in tasks if t.get("priority") == priority]

        # 未知状态排最后，避免 .index() 抛 ValueError
        tasks.sort(key=lambda t: _TASK_ORDER.index(t["status"])
                   if t.get("status") in _TASK_ORDER else len(_TASK_ORDER))
        return tasks

    def stats(self, project: str = "") -> dict:
        tasks = self.list_tasks(project)
        by_status: dict[str, int] = {}
        by_priority: dict[str, int] = {}
        for t in tasks:
            st = t.get("status", "pending")
            by_status[st] = by_status.get(st, 0) + 1
            pr = t.get("priority", "P2")
            by_priority[pr] = by_priority.get(pr, 0) + 1
        total = len(tasks)
        done = by_status.get("done", 0)
        return {
            "total": total, "by_status": by_status, "by_priority": by_priority,
            "completion_pct": round(done / total * 100) if total > 0 else 0,
        }

    def create(self, title: str, description: str = "", project: str = "",
               priority: str = "P2") -> dict:
        """创建任务 (38 C1: /api/task/create 曾 404) — 写入 tasks.json。

        保持原文件格式: dict(TaskManager: state 字段) / list(status 字段)。
        """
        import uuid
        tasks_file = self._find_tasks_file(project)
        tasks_file.parent.mkdir(parents=True, exist_ok=True)
        task_id = f"T{datetime.now().strftime('%H%M%S')}{uuid.uuid4().hex[:4]}"
        now = datetime.now().isoformat()
        data = {}
        if tasks_file.exists():
            try:
                data = json.loads(tasks_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}
        if isinstance(data, list):
            data.append({
                "id": task_id, "title": title, "description": description,
                "status": "pending", "priority": priority,
                "created_at": now, "updated_at": now,
            })
        else:
            if not isinstance(data, dict):
                data = {}
            data[task_id] = {
                "id": task_id, "title": title, "description": description,
                "state": "created", "priority": priority,
                "created_at": now, "updated_at": now,
            }
        # P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃损坏 tasks。
        _tmp = tasks_file.with_name(tasks_file.name + ".tmp")
        _tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        _tmp.replace(tasks_file)
        entry = data[task_id] if isinstance(data, dict) else data[-1]
        return {"ok": True, "id": task_id, "task": entry}

    def cancel(self, task_id: str, project: str = "") -> dict:
        return self._update_status(task_id, "cancelled", project)

    def retry(self, task_id: str, project: str = "") -> dict:
        return self._update_status(task_id, "created", project)

    def _update_status(self, task_id: str, new_status: str, project: str) -> dict:
        tasks_file = self._find_tasks_file(project)
        if not tasks_file.exists():
            return {"error": "Tasks file not found", "code": 404}
        try:
            data = json.loads(tasks_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                # TaskManager 格式: 改 state 字段 (TaskManager 枚举: created/paused)
                for tid, t in data.items():
                    if isinstance(t, dict) and t.get("id", tid) == task_id:
                        t["state"] = new_status
                        t["updated_at"] = datetime.now().isoformat()
                        _tmp = tasks_file.with_name(tasks_file.name + ".tmp")
                        _tmp.write_text(
                            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                        _tmp.replace(tasks_file)
                        return {"ok": True}
            elif isinstance(data, list):
                for t in data:
                    if t.get("id") == task_id:
                        t["status"] = self._normalize_status(new_status)
                        _tmp = tasks_file.with_name(tasks_file.name + ".tmp")
                        _tmp.write_text(
                            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                        _tmp.replace(tasks_file)
                        return {"ok": True}
            return {"error": f"Task {task_id} not found", "code": 404}
        except Exception as e:
            return {"error": str(e), "code": 500}


# ── Experiment ──────────────────────────────────────────────


class ExperimentAdapter:
    """Experiment 数据适配器 — 实验追踪 + WandB 桥接。

    存储: memory/experiments.jsonl
    """

    def __init__(self, base_dir: str | Path | None = None):
        """base_dir: 存储根目录 (默认 PROJECT_ROOT/memory) — P3 (2026-08-06):
        测试可注入 tmp_path 隔离, 不再读写生产 memory/experiments.jsonl。"""
        self.exp_dir = Path(base_dir) if base_dir else PROJECT_ROOT / "memory"
        self.exp_file = self.exp_dir / "experiments.jsonl"

    def _read_all(self) -> list[dict]:
        if not self.exp_file.exists():
            return []
        entries = []
        for line in self.exp_file.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return entries

    def _append(self, entry: dict) -> None:
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        with open(self.exp_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _rewrite(self, entries: list[dict]) -> None:
        self.exp_file.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
            encoding="utf-8")

    def list_experiments(self, project: str = "", status: str = "") -> list[dict]:
        entries = self._read_all()
        if project:
            entries = [e for e in entries if e.get("project") == project]
        if status:
            entries = [e for e in entries if e.get("status") == status]
        entries.sort(key=lambda e: e.get("created_at", ""), reverse=True)
        return entries

    def create(self, name: str, project: str = "", config: dict | None = None,
               tags: list[str] | None = None,
               fingerprint: str | None = None, dataset_version: str | None = None) -> dict:
        """创建实验 (30  可复现性): 若未提供 fingerprint 则由 config+tags 派生。
        fingerprint = sha256(规范化的 config JSON)。"""
        import uuid
        now = datetime.now().isoformat()
        cfg = config or {}
        if not fingerprint:
            import hashlib
            canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            fingerprint = f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"
        entry = {
            "id": f"exp-{uuid.uuid4().hex[:8]}",
            "name": name, "project": project, "status": "queued",
            "config": cfg, "tags": tags or [],
            "fingerprint": fingerprint,
            "dataset_version": dataset_version,
            "metrics": {}, "created_at": now, "started_at": None,
            "completed_at": None, "duration_sec": None,
        }
        self._append(entry)
        return entry

    def start(self, exp_id: str) -> dict | None:
        entries = self._read_all()
        for e in entries:
            if e["id"] == exp_id and e["status"] == "queued":
                e["status"] = "running"
                e["started_at"] = datetime.now().isoformat()
                self._rewrite(entries)
                return e
        return None

    def update_metrics(self, exp_id: str, metrics: dict) -> dict | None:
        entries = self._read_all()
        for e in entries:
            if e["id"] == exp_id:
                e["metrics"] = {**e.get("metrics", {}), **metrics}
                self._rewrite(entries)
                return e
        return None

    def complete(self, exp_id: str, success: bool = True) -> dict | None:
        entries = self._read_all()
        for e in entries:
            if e["id"] == exp_id and e["status"] == "running":
                e["status"] = "completed" if success else "failed"
                e["completed_at"] = datetime.now().isoformat()
                if e.get("started_at"):
                    start = datetime.fromisoformat(e["started_at"])
                    e["duration_sec"] = int((datetime.now() - start).total_seconds())
                self._rewrite(entries)
                return e
        return None

    def stop(self, exp_id: str) -> dict:
        entries = self._read_all()
        for e in entries:
            if e["id"] == exp_id and e["status"] in ("running", "queued"):
                e["status"] = "cancelled"
                e["completed_at"] = datetime.now().isoformat()
                self._rewrite(entries)
                return {"ok": True, "experiment": e}
        return {"error": f"Experiment {exp_id} not found or not stoppable", "code": 404}

    def stats(self, project: str = "") -> dict:
        entries = self.list_experiments(project)
        by_status: dict[str, int] = {}
        for e in entries:
            s = e.get("status", "unknown")
            by_status[s] = by_status.get(s, 0) + 1
        running = by_status.get("running", 0)
        return {"total": len(entries), "by_status": by_status, "running": running}


# ═══════════════════════════════════════════════════════
# HTTP Handler
# ═══════════════════════════════════════════════════════

_agent_registry_lock = threading.Lock()
_agent_registry = None
_event_bus_lock = threading.Lock()
_event_bus = None

# 42 R2: 系统身份绑定 — 特权端点 (tools/execute / agent/spawn) 需携带服务端 token。
# token 存在 state/agent_token.txt (git-ignored), 由 api_server 首启时生成, 插件同文件读取。
_token_lock = threading.Lock()
_agent_token: str | None = None
# M8 (2026-08-06): 绝对路径基于 PROJECT_ROOT — 曾 "state/agent_token.txt" 相对 CWD,
#   与 tokens.py 的 _REPO_ROOT 绝对路径不一致 (换 CWD 启动 → 各读一个文件 → token 失配)。
AGENT_TOKEN_FILE = PROJECT_ROOT / "state" / "agent_token.txt"


def _get_agent_token() -> str:
    """读取/创建服务端 token (幂等)。外部客户端无此文件 → 无法冒充。"""
    global _agent_token
    with _token_lock:
        if _agent_token:
            return _agent_token
        from pathlib import Path
        p = AGENT_TOKEN_FILE
        if p.exists():
            _agent_token = p.read_text(encoding="utf-8").strip()
        else:
            import secrets
            _agent_token = secrets.token_hex(16)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_agent_token, encoding="utf-8")
        return _agent_token



#   token" — 任何本机进程 (curl/python/恶意本地程序) 无凭据可拿 main 身份 → 冒充
#   main 调 terminate/sleep/delete 等特权端点。收紧: 必须带 X-Admin-Key, key 从
#   env AGENT_ADMIN_KEY 或 state/admin.key 读 (首启生成 + 日志打印)。桌面端 Electron
#   走 IPC 读 token 文件不受影响; web 兜底需配置 admin key (见 10_TODO)。
_ADMIN_KEY_FILE = PROJECT_ROOT / "state" / "admin.key"
_admin_key_lock = threading.Lock()
_admin_key: str | None = None


def _get_admin_key() -> str:
    """读取/生成 admin key (幂等) — main-token 端点凭据, 防本机进程无凭据提权。

    优先级: env AGENT_ADMIN_KEY > state/admin.key (首启 secrets.token_hex(16) 生成,
    并打印到日志供 web 模式配置)。注意: 本函数自身不写日志, 调用方 (端点) 打印。
    """
    global _admin_key
    with _admin_key_lock:
        if _admin_key:
            return _admin_key
        import os
        import secrets
        env_key = os.environ.get("AGENT_ADMIN_KEY", "").strip()
        if env_key:
            _admin_key = env_key
            return _admin_key
        p = _ADMIN_KEY_FILE
        if p.exists():
            _admin_key = p.read_text(encoding="utf-8").strip()
        else:
            _admin_key = secrets.token_hex(16)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_admin_key, encoding="utf-8")
        return _admin_key


def _authenticate(headers: dict) -> str | None:
    """S8 (2026-08-05): per-agent 身份识别 — X-Agent-Token → 调用者 agent_id。

    优先 per-agent token (state/agent_tokens.json), 兼容旧系统 token (→ main)。
    X-Agent-Id 头可作提示但不作为凭据 (token 才是身份证据)。
    """
    try:
        from src.agent.tokens import resolve_identity
        return resolve_identity(headers.get("X-Agent-Token"))
    except Exception:
        return None


def get_agent_registry():
    """惰性加载 AgentRegistry (21 ) — 首个请求时建库+加载缓存。

    首次加载即引导注册分层 core agents（分层 agent 架构通电）— 确保
    main/planner/memory_manager 三 core + coding/research/experiment 三 worker
    存在且 READY。幂等（daemon 引导过则跳过）。
    """
    global _agent_registry
    with _agent_registry_lock:
        if _agent_registry is None:
            # `python src/server/api_server.py` 时 sys.path[0] = 脚本目录, 需补项目根
            root = str(Path(__file__).resolve().parents[2])
            if root not in sys.path:
                sys.path.insert(0, root)
            from src.agent.registry import AgentRegistry  # 延迟 import 避免启动依赖
            from src.daemon import ensure_core_agents  # 分层 agent 通电: 无注册则引导

            _agent_registry = AgentRegistry()
            ensure_core_agents(_agent_registry)
        return _agent_registry


def ensure_project_agents(registry, project: str) -> None:
    """🔒  (2026-08-10): 实体层隔离 — 项目首次收到消息时懒注册项目专属 agents。

    折中方案 (用户拍板): 重要 agent (main/planner/memory_manager) 每项目一个实例 —
    project 非空且该项目三件套未注册 → spawn (name 带项目后缀便于区分), 置 READY。
    幂等: 已注册 (同 template_id+project 且非 TERMINATED) → 跳过。
    daemon 每 tick 的 sync_agent_pool 会自动接管新注册的 READY agent (Group Bus 按
    project 过滤消费 — 项目消息只进项目 main, 全局 main 不抢)。
    """
    if not project:
        return
    from src.agent.models import AgentStatus
    project_agents = [
        a for a in registry.list_agents()
        if (a.project or "") == project
        and getattr(getattr(a, "status", None), "value", None) != AgentStatus.TERMINATED.value
    ]
    # 三件套顺序: main 先注册 → planner/memory_manager 的 manager 指向项目 main
    main_id = next((a.id for a in project_agents if a.template_id == "main"), None)
    specs = [("main", "主协调"), ("planner", "规划"), ("memory_manager", "记忆管理")]
    for template_id, name in specs:
        if any(a.template_id == template_id for a in project_agents):
            continue
        agent = registry.register_core(template_id, f"{name}·{project}",
                                       manager_id=main_id or "main", project=project)
        if main_id is None and template_id == "main":
            main_id = agent.id

            #   manager 设为自己 (自治顶层), 不挂在全局 main 下 → Agent 树不嵌套。
            registry.set_manager(agent.id, agent.id)
        try:
            registry.transition(agent.id, AgentStatus.READY)
        except ValueError:
            pass


def get_event_bus():
    """惰性加载 SQLiteEventBus — 供 /api/agent/<id>/task 发 TASK_CREATED。

    N10 (2026-08-05): 接 agent_resolver (registry.get) → HTTP 面跨 Group 控制兜底激活
    (41 §L3 第二道: 控制事件 target 是 Worker 且 source ≠ worker.manager → 拒绝投递)。
    经本 bus 的现有发布全安全: task/report/escalate/collab 均 target=None 广播或
    target=main (manager) — 见 10_TODO N10 记录。
    """
    global _event_bus
    with _event_bus_lock:
        if _event_bus is None:
            root = str(Path(__file__).resolve().parents[2])
            if root not in sys.path:
                sys.path.insert(0, root)
            from src.events.sqlite_bus import SQLiteEventBus  # 延迟 import 避免启动依赖

            _event_bus = SQLiteEventBus(
                Path(root) / "state" / "event_bus.db",
                # 延迟 lambda: get_agent_registry 首次调用才建库注册 core agents
                agent_resolver=lambda aid: get_agent_registry().get(aid),
            )
        return _event_bus


_collaborator_lock = threading.Lock()
_collaborator = None


def get_collaborator():
    """惰性加载 CollaborationOrchestrator (39 MA1) — 供 /api/collab/* 端点。

    共享 daemon 同款 registry/bus 单例，协作事件与 Agent 派发链路同库。
    """
    global _collaborator
    with _collaborator_lock:
        if _collaborator is None:
            root = str(Path(__file__).resolve().parents[2])
            if root not in sys.path:
                sys.path.insert(0, root)
            from src.agent.collaboration import CollaborationOrchestrator  # 延迟 import

            # 42 P3-1: api_server 是"写侧"门面 (同步 start/confirm/query, 不 drain)。
            # consumer_id 用独立 "api-collab" — 与 daemon 编排器的 "main" 游标彻底隔离, 无双实例竞争。
            _collaborator = CollaborationOrchestrator(
                get_event_bus(), get_agent_registry(),
                state_dir=Path(root) / "state" / "collab_state",
                archive_dir=Path(root) / "state" / "collab_archive",
                consumer_id="api-collab",
            )
        return _collaborator


_transfer_store: Any | None = None
_transfer_loop: Any | None = None
_transfer_lock = threading.Lock()  # M9: 防止并发首请求双实例化


def get_transfer_components():
    """惰性加载 Transfer 后端 (33) — PatternStore + BorrowValidateLoop。



    M9: 加锁防止并发首请求竞态 → 双实例化。
    """
    global _transfer_store, _transfer_loop
    if _transfer_store is None:
        with _transfer_lock:
            if _transfer_store is None:  # 双重检查
                root = str(Path(__file__).resolve().parents[2])
                if root not in sys.path:
                    sys.path.insert(0, root)
                from src.transfer.pattern_store import PatternStore
                from src.transfer.borrow_validate import BorrowValidateLoop

                _transfer_store = PatternStore(store_path=Path(root) / "memory" / "transfer_patterns.jsonl")
                _transfer_loop = BorrowValidateLoop(
                    store=_transfer_store,
                    persist_path=Path(root) / "memory" / "transfer_hypotheses.jsonl",
                )
    return _transfer_store, _transfer_loop


# ── Agent 任务派发辅助 (worker_type ↔ template 映射) ──

_WORKER_TEMPLATE_BY_CAPABILITY: list[tuple[set[str], str]] = [
    ({"training_monitor", "evaluation"}, "experiment"),
    ({"research", "evaluation"}, "research"),
    ({"coding", "debug"}, "coding"),
]


def _infer_worker_type(capabilities: list[str] | tuple[str, ...]) -> str:
    """按 capabilities 推断默认 worker_type (26 模型路由/21  能力映射)。"""
    caps = set(capabilities)
    for cap_set, worker_type in _WORKER_TEMPLATE_BY_CAPABILITY:
        if caps & cap_set:
            return worker_type
    return "coding"


def _template_for_worker_type(worker_type: str) -> str:
    """worker_type → 事件 payload 里的 assignee_template (Scheduler spawn 用)。"""
    if worker_type in ("research", "experiment", "coding"):
        return worker_type
    return "coding"


# ── N9 (2026-08-05): v2.0 Interaction Layer API 辅助 ──


def _event_group_of(se, registry) -> str | None:
    """事件归属 group (单 SSE 连接前端分流, 2026-08-12)。

    target 优先 (human_request 的 target 是目标 agent; 跨组委托按接收方);
    target 是 "human" (agent 回复人) 或无 → 退回 source。
    agent id → 其 template_id (group); 非 agent id (本身已是 group/模板名) → 原样。
    广播/系统事件 (两端均无归属) → None → 前端归 "__all__" (当前视图)。


    每项目一个实例) 曾统一归 template → 项目 A/B 的 main 事件都归 "main" →
    单 SSE 连接下前端两个项目 main 视图共用同组 → 跨项目串线。
    隔离模板返回 **agent id** (每实例独立组, 与前端 group() 对齐);
    全局 worker (template 复用) 保持 template 组。
    """
    for cand in (se.target, se.source):
        if not cand or cand in ("human", "system"):
            continue
        a = registry.get(cand)
        if a is not None:
            if a.template_id in ("main", "planner", "memory_manager"):
                return a.id  # 隔离模板: 每项目实例独立组
            return a.template_id
        return cand
    return None


def _event_to_dict(evt) -> dict[str, Any]:
    """总线 Event → v2 API JSON (Group 对话视图/Event Stream 消费)。


      - type         = L4 协议类型 (7 个)
      - payload.event_type = L3 域事件类型 (若有)
    旧事件无 protocol_type → 从域类型推导协议类型 (向后兼容)。
    protocol_type 一律用推导后的 L4 协议类型 (se.type) — 前端统一按它渲染。
    """
    se = from_bus_event(evt)
    d = se.to_dict()
    d["seq"] = evt.seq
    d["ts"] = evt.ts
    d["status"] = evt.status
    d["protocol_type"] = se.type.value

    #   广播/系统事件省略该字段 (前端归 "__all__" 当前视图)。加字段失败绝不影响流。
    try:
        _g = _event_group_of(se, get_agent_registry())
    except Exception:
        _g = None
    if _g:
        d["group"] = _g
    return d


def _parse_event_seq(s: str | None) -> int:
    """'after' 参数 → seq: 支持 int 或 evt_xxxx 公共 id。非法 → 0。"""
    if not s:
        return 0
    s = str(s).strip()
    if s.startswith("evt_"):
        try:
            return max(0, int(s[4:]))
        except ValueError:
            return 0
    try:
        return max(0, int(s))
    except ValueError:
        return 0


def _group_members(registry, group_id: str) -> set[str]:
    """Group 成员 = 该 Group Manager 身份 + 直接归属的 workers (39  Group 边界)。

    Group Manager 定义 (对齐 build_group_bus): group_id 是模板名 (coding) 时,
    Manager = template_id==group_id 的 agent (如 coding_1); group_id 是实例 id 时直接用。
    main Group 额外收录 template_id=="main" 的主协调实例 (编排器可能用 main_1)。
    查不到的 registry (异常) → 兜底仅返回 group_id 本身。


       main 对话页曾看到 coding/research/experiment 全部定向消息 (串线)。
       main 视图只显示 target/source ∈ {main, main_1} 或广播 (target IS NULL) 的事件。
       human 消息 (source="human") 经其 target ∈ members (如 target="main") 可见,
       无需把 "human" 加进 members — 加了反而让所有 agent 的回复 (target="human")
       都串进 main 视图。


       → coding 组对话看不到 coding_1 的回复 (2026-08-05 实测 verify 过滤回复)。
    """
    members = {group_id}
    try:
        if group_id == "main":
            # main 视图: 只收主协调实例, 不收 workers (B7 串线修复)
            for a in registry.list_agents():
                if a.template_id == "main":
                    members.add(a.id)  # main_1 等主协调实例
            return members  # 提前返回, 不走下面的通用 workers 收录
        # 其他 Group: Manager = template_id==group_id 或 id==group_id 的实例 (如 coding_1).
        manager_id = None
        for a in registry.list_agents():
            if a.id == group_id or a.template_id == group_id:
                members.add(a.id)
                if manager_id is None:
                    manager_id = a.id

        if manager_id:
            for a in registry.list_agents():
                if a.manager_id == manager_id:
                    members.add(a.id)
    except Exception:
        pass
    return members


def _as_bool(value: Any, default: bool = True) -> bool:
    """M6 (2026-08-06): 宽松布尔解析 — `bool("false")` 是 True 的坑。

    前端/外部可能传字符串 "false"/"0"/"no" — Python bool() 对非空串恒 True →
    experiment 误标记成功。归一: "false"/"0"/"no"/"off"/"none"/空 → False。
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in ("false", "0", "no", "off", "none", "")



#   (对话记录持久化在 SQLite), 不走前端注入。
#   注意: 用 adapter 期望的 {name, description, parameters} 格式 —
#   曾 OpenAI {type, function:{...}} 格式 → adapter 读 t.get("name") 为空 → 400
AGENT_HISTORY_SCHEMA = {
    "name": "agent_history",
    "description": "Read recent main-chat history (stored locally in event_bus.db)",
    "parameters": {"type": "object", "properties": {
        "limit": {"type": "integer", "description": "条数, 默认 10"},
    }},
}


#   chat/complete (Sub-Chat + 普通对话) 增加 web_search — LLM 可主动联网查资料。
#   adapter 期望 {name, description, parameters} 格式 (同 AGENT_HISTORY_SCHEMA)。
WEB_SEARCH_SCHEMA = {
    "name": "web_search",
    "description": "Search the web for current information. Returns title, URL, and snippet for each result. "
                   "Use for: finding recent papers, documentation, news.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Search query"},
        "max_results": {"type": "integer", "description": "Max results (default 5)"},
    }, "required": ["query"]},
}


def _exec_web_search(args: dict) -> str:
    """执行 web_search 工具 (普通对话/Sub-Chat 联网) — 复用 WebSearchTool 实现。"""
    try:
        from src.tools.base import WebSearchTool
        result = WebSearchTool().execute(query=str(args.get("query", "")),
                                         max_results=int(args.get("max_results", 5) or 5))

        #   .ok 是类方法恒真 + .data 不存在 → AttributeError → LLM 收到"异常")
        if not result.success:
            return f"web_search 失败: {result.error or '无结果'}"
        out = result.output
        return str(out) if out is not None else "web_search 无输出"
    except Exception as exc:
        return f"web_search 异常: {type(exc).__name__}: {str(exc)[:120]}"


def _sanitize_error(exc: Exception) -> str:
    """E1 (2026-08-06): 500 响应不泄露内部路径 — 日志留 detail, 响应给类型名 + 截断。

    曾 `{"error": str(e)}` 直接回显 OSError/ValueError 的内部路径 (如 C:/Users/...)，
    本地攻击者可据此探测目录结构。API_DEBUG=1 时保留详情 (排障)。
    """
    detail = str(exc)
    if os.environ.get("API_DEBUG") == "1":
        return detail
    # 剥离常见绝对路径 (Windows 盘符 / 正反斜杠) — 响应只留类型 + 短信息
    import re as _re
    cleaned = _re.sub(r"[A-Za-z]:[\\/][^:;\n]{0,60}", "<path>", detail)
    cleaned = _re.sub(r"(?:\.\.?[\\/]){1,}[^:;\n]{0,40}", "<path>", cleaned)
    return f"{type(exc).__name__}: {cleaned[:160]}"


def _sanitize_project(project: str) -> str:
    """C6 (2026-08-06): project 参数路径穿越防护 — 拒绝 `..` 越界与空字节。

    曾 project 直插 Path(project)/"memory" 或 /"tasks" → `..` 可越到任意目录
    JSON 读/写/删 (C6)。⚠️ 允许绝对路径 — memory/task 端点设计上就传绝对项目路径
    (如 C:/Users/.../DemoLab), 拒绝会破坏核心功能。防护点 = 路径穿越分量 (`..`)
    与空字节, 防 project=C:/x/../../secret 逃逸。
    """
    if not project:
        return project
    s = str(project)
    p = Path(s)
    if ".." in p.parts or "\x00" in s:
        raise ValueError("project 不能包含 .. (C6 路径穿越防护)")
    return s


def _normalize_project(project: str) -> str:
    """②b (2026-08-15 用户实测「工作区不回复」): 项目路径分隔符归一。

    前端工作区 URL/请求传正斜杠 (D:/C盘/...), 后端 agent 注册用系统分隔符
    (Windows 反斜杠 D:\\C盘\\...) → GroupBus 项目过滤严格相等 → 消息掉虚空
    pending 永不回复。在 API 边界 (写消息/查历史/SSE) 统一为系统分隔符。
    """
    if not project:
        return project
    s = str(project)
    return s.replace("/", os.sep) if os.sep == "\\" else s


def _detect_text_encoding(head: bytes) -> str | None:
    """/api/fs/read 编码探测 (2026-08-15): BOM (UTF-8/16/32) → NUL 判定二进制
    → utf-8/gbk/big5 严格解码 (中文 Windows 老文件 GBK 常见)。返回 None = 二进制。
    """
    if head[:4] in (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE):
        return "utf-32"
    if head[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return "utf-16"
    if head[:3] == codecs.BOM_UTF8:
        return "utf-8-sig"
    if b"\x00" in head:
        return None  # 二进制
    for enc in ("utf-8", "gbk", "big5"):
        try:
            head.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return None


def _extract_doc_text(path: Path) -> str | None:
    """老 Word .doc (97-2003, OLE 复合文档) → 正文文本 (olefile + FIB 解析)。


    支持 docx), 后端尽力提取 — WordDocument 流 + FIB fcMin/fcMac 定位正文
    (UTF-16LE), 清控制符。复杂文档 (piece table/加密/嵌套) 提取失败 →
    None, 调用方走通用二进制兜底 (hex dump)。
    """
    try:
        import olefile
        if not olefile.isOleFile(str(path)):
            return None
        ole = olefile.OleFileIO(str(path))
        try:
            if not ole.exists("WordDocument"):
                return None
            word = ole.openstream("WordDocument").read()
            if len(word) < 0x20:
                return None
            import struct
            fc_min, fc_mac = struct.unpack_from("<II", word, 0x18)
            if fc_mac <= fc_min or fc_mac > len(word):
                return None
            text = word[fc_min:fc_mac].decode("utf-16-le", errors="replace")
            # 控制符清理 (\x07 单元格结束 / \x0b 分页 等), 保留换行/回车/制表
            import re
            text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
            text = text.strip()
            return text or None
        finally:
            ole.close()
    except Exception:
        return None


# M5 (2026-08-06): 扩展沙箱覆盖 — dataset_inspect/plot/metric_summary 也接受 path 参数
# 但此前未纳入 _validate_tool_path → 可读取任意路径绕过沙箱。
_PATH_TOOLS = frozenset({"file_read", "file_tree", "file_write", "doc_read", "code_search",
                         "dataset_inspect", "plot", "metric_summary"})
# M5: 工具参数名不全是 "path" — plot 用 "data"/"output", metric_summary 用 "runs"
_PATH_ARG_NAMES: dict[str, tuple[str, ...]] = {
    "plot": ("data", "output"),
    "metric_summary": ("runs",),
}


def _validate_tool_path(tool_name: str, args: dict, agent) -> str | None:
    """C5+M5 (2026-08-06): 工具路径沙箱 — 所有接受文件路径的工具均限制在 PROJECT_ROOT +
    项目继承可读根内。曾 /api/tools/execute 直调 ToolRegistry.execute 无沙箱 →
    任意文件读 + 泄露 main token 即可 RCE (读 .env / 写文件 / python shell)。
    M5 扩展: dataset_inspect/plot/metric_summary 的非标准参数名 (data/output/runs)。
    返回错误串或 None (通过)。"""
    if tool_name not in _PATH_TOOLS:
        return None
    # M5: 不同工具用不同参数名传路径
    arg_names = _PATH_ARG_NAMES.get(tool_name, ("path",))
    # 收集该工具所有路径参数值
    paths_to_check: list[str] = []
    for aname in arg_names:
        val = str(args.get(aname) or "")
        if val:
            paths_to_check.append(val)
    # metric_summary: runs 是数组
    if tool_name == "metric_summary":
        runs = args.get("runs")
        if isinstance(runs, list):
            for r in runs:
                if isinstance(r, str) and r.strip():
                    paths_to_check.append(r.strip())
    if not paths_to_check:
        return None  # 无路径参数的工具调用不拦截 (工具自身校验)
    try:
        from src.tools.project_scope import is_within, own_root, readable_roots
    except Exception:
        return None  # project_scope 不可用 → 不拦截 (降级)
    proj = getattr(agent, "project", "") or ""
    if tool_name == "file_write":
        roots = [own_root(proj)] if proj else [PROJECT_ROOT]
    else:
        roots = readable_roots(proj) if proj else [PROJECT_ROOT]
    roots = [r for r in roots if r] or [PROJECT_ROOT]
    for p in paths_to_check:
        if not is_within(p, roots):
            return (f"权限拒绝: 工具 {tool_name} 的路径超出可访问根 (C5/M5 沙箱)。"
                    f"path={p} 不在 {roots} 内")
    return None


def _resolve_group_target(registry, target: str, project: str = "") -> str:
    """B8 (2026-08-06): 组名 → Group Manager 实例 id (确保 target = 消费者 id)。


    寻址从"三套规则打补丁"收敛为**单规则**, 模板名可直接构造候选 id:
      1. 已是 agent id (registry 精确命中) → 原样
      2. 模板名 + project 非空 → 候选 `{role}@{project}` 项目实例
      3. 模板名 → 全局候选 `{role}:g` 实例
      4. 组别名 "main" → 项目 main id (懒注册后由 sync_agent_pool 接管) / 保持 "main"
      5. 回退: 扫 registry 同模板 ready/running agent (兼容存量旧 id)
      查不到 → 原样 (bus 的 agent_resolver 组名解析兜底)
    """
    if not target:
        return target

    #   target_aliases 认它; 无 project → 保持 "main", 有 project → 项目 main 实例
    if target == "main":
        if project:
            try:
                for a in registry.list_agents():
                    if a.template_id == "main" and (a.project or "") == project:
                        st = getattr(a.status, "value", None)
                        if st in ("ready", "running"):
                            return a.id  # 项目 main (懒注册后由 sync_agent_pool 接管)
            except Exception:
                pass
        return target
    try:
        if registry.get(target) is not None:
            return target  # 已是 agent id (新旧格式都精确命中)

        def _role_key(t: str) -> str:
            return t.replace("_", "-") if t == "memory_manager" else t

        # 2. 项目实例候选: 模板名 → role@project (新 id 直接构造)
        if project:
            from src.agent.models import _project_key
            cand = f"{_role_key(target)}@{_project_key(project)}"
            a = registry.get(cand)
            if a is not None:
                st = getattr(a.status, "value", None)
                if st in ("ready", "running"):
                    return cand
        # 3. 全局实例候选: role:g
        cand_g = f"{_role_key(target)}:g"
        a = registry.get(cand_g)
        if a is not None:
            st = getattr(a.status, "value", None)
            if st in ("ready", "running"):
                return cand_g
        # 4. 回退: 同模板 ready/running (兼容存量旧 id role_N)
        for a in registry.list_agents():
            if a.template_id == target:
                if project and (a.project or "") != project:
                    continue
                st = getattr(a.status, "value", None)
                if st in ("ready", "running"):
                    return a.id
    except Exception:
        pass
    return target


def _is_image_magic(p: Path) -> bool:
    """C4 (2026-08-06): 真实图片 magic bytes 校验 — 防任意文件外泄。

    曾 visual_analyze 对任意本地文件 (如 .env / agent_tokens.json) read_bytes →
    base64 → 发 MiMo, 返回描述可读文件内容 (C4) + 消耗配额。只认常见图片魔数。
    """
    try:
        with open(p, "rb") as fh:
            head = fh.read(16)
    except OSError:
        return False
    return (
        head.startswith(b"\x89PNG\r\n\x1a\n")   # PNG
        or head.startswith(b"\xff\xd8\xff")       # JPEG
        or head.startswith(b"GIF87a") or head.startswith(b"GIF89a")  # GIF
        or head.startswith(b"BM")                 # BMP
        or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")  # WebP
    )


def visual_analyze_image(image_path: str, prompt: str = "", model: str = "") -> dict[str, Any]:
    """视觉分析 (27  visual_analyze, 26  主力 MiMo) — 图片 → 文字描述。

    实测: api.mimo.ai 不可达(000), 正确域名为 api.xiaomimimo.com/v1 (test_mimo.py 验证, 401=可达需认证)。
    base_url/model 可用环境变量 MIMO_BASE_URL / MIMO_MODEL 覆盖; model 参数优先 (2026-08-05: 设置里可选识图模型)。
    """
    import io
    import mimetypes

    try:
        key = os.environ.get("MIMO_API_KEY") or os.environ.get("XIAOMI_API_KEY")
        base_url = os.environ.get("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1")

        #   model 参数 > settings > env MIMO_MODEL 默认
        if not model:
            try:
                from src.server.agent_models import AgentModelStore
                v = AgentModelStore().get_vision()
                if v.get("model_id"):
                    model = v["model_id"]
                    # 若配置了视觉 provider 的 base_url, 用它 (支持 opencode_zen 等 OpenAI 兼容 provider)
                    if v.get("provider_id"):
                        from src.server.provider_store import ProviderStore
                        prov = ProviderStore().get(v["provider_id"])
                        if prov:
                            if prov.get("base_url"):
                                base_url = prov["base_url"]

                            #   fallback 到 MIMO_API_KEY — 支持 opencode_zen 接入识图
                            if prov.get("api_key"):
                                key = prov["api_key"]
            except Exception:
                pass
        if not key:
            return {"error": "识图 provider 未配置 api_key (在设置 → 模型/Provider 里填, 或设 MIMO_API_KEY 环境变量)"}
        model = model or os.environ.get("MIMO_MODEL", "mimo-v2.5")

        # 规范化路径: 支持 file:// 前缀 / 正反斜杠
        p = image_path
        if p.startswith("file://"):
            p = p[len("file://") :].lstrip("/")
        p = p.replace("/", os.sep) if os.sep == "\\" else p
        target = Path(p)
        if not target.is_file():
            return {"error": f"image not found: {image_path}"}

        if not _is_image_magic(target):
            return {"error": f"not a real image: {image_path}"}

        mime, _ = mimetypes.guess_type(str(target))
        if not mime or not mime.startswith("image/"):
            mime = "image/png"

        # 大图下采样: MiMo 对超大图/超长 base64 易返回空 content (推理 token 吃满输出)。PIL 可用则压到 ≤1280px。
        img_bytes = target.read_bytes()
        try:
            from PIL import Image  # 随 matplotlib 安装, 视觉端依赖

            img = Image.open(io.BytesIO(img_bytes))
            w, h = img.size
            if max(w, h) > 1280:
                scale = 1280 / max(w, h)
                img = img.convert("RGB").resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                img_bytes = buf.getvalue()
                mime = "image/jpeg"
        except ImportError:
            pass  # PIL 不可用则原样发送

        b64 = base64.b64encode(img_bytes).decode()
        from openai import OpenAI  # 延迟 import (api_server 零外部依赖为原则, openai 仅视觉端需要)

        # M3 (2026-08-06): 显式超时 — 曾无 timeout (OpenAI 默认 600s), blocking 端点挂线程

        #   OpenAI SDK 默认 UA (403 Cloudflare 1010), 同 api_adapter/chat-complete 反爬策略。
        #   否则识图选 zen provider 时 403。
        client = OpenAI(
            api_key=key, base_url=base_url, timeout=60.0, max_retries=1,
            default_headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            },
        )
        default_prompt = (
            "用中文详细描述这张图片的内容。如果是图表/曲线，说明趋势、关键数值和异常点；"
            "如果是截图，转述其中的文字、代码和关键信息。"
        )

        # 空结果重试: MiMo 是推理模型, 首轮可能 content 为空 (reasoning 吃满); 用更简短提示重试一次
        attempts = [(prompt.strip() or default_prompt, 4000), ("描述这张图片的内容。", 4000)]
        for attempt_text, max_tokens in attempts:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": attempt_text},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ],
                    }
                ],
                max_tokens=max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return {"description": content}
        return {"error": "MiMo returned empty description (image too large or unsupported)"}
    except Exception as e:  # noqa: BLE001 — 前端兜底, 不崩溃
        return {"error": str(e)}


class SettingsAdapter:
    """外观设置持久化 (38  自定义外观: 主题色/壁纸/玻璃透明度)。

    存储: memory/settings.json — {appearance: {accent, wallpaper, glassOpacity, ...}}
    """

    _DEFAULTS: dict = {
        "appearance": {
            "accent": "#00d992",
            "accentAuto": True,
            "wallpaper": "",
            "wallpaperBlur": 0,
            "wallpaperDim": 0.3,
            "glassOpacity": 1.0,
            "glassBlur": 16,
        }
    }

    def __init__(self):
        self.settings_file = PROJECT_ROOT / "memory" / "settings.json"
        self._lock = threading.Lock()  # H3: 读-改-写串行, 防并发 save 丢更新

    def get(self) -> dict:
        with self._lock:
            return self._get()

    def _get(self) -> dict:
        if not self.settings_file.exists():
            return self._merge({})
        try:
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
            return self._merge(data if isinstance(data, dict) else {})
        except (json.JSONDecodeError, OSError):
            return self._merge({})

    def set(self, settings: dict) -> dict:
        """合并保存 — 只更新提供的键，保留默认值。返回合并后的完整设置。"""
        with self._lock:  # H3: 读-改-写原子, 曾并发 set 互相覆盖 (改 opacity 丢 wallpaper)
            merged = self._merge(settings)
            self.settings_file.parent.mkdir(parents=True, exist_ok=True)
            # P3-9 (2026-08-06): 原子写 tmp→replace — 曾 write_text 直接写, 崩溃损坏 settings。
            _tmp = self.settings_file.with_name(self.settings_file.name + ".tmp")
            _tmp.write_text(
                json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
            _tmp.replace(self.settings_file)
            return merged

    def _merge(self, incoming: dict) -> dict:
        """合并 incoming 到当前设置: 先读文件 → incoming 覆盖 → 缺键补默认。

        保证结构完整: 无文件/空文件时也返回完整 appearance 默认结构（曾返回 {} 致 GET 崩溃）。
        保留已有值: 非从默认值起步 — 曾致每次 save 覆盖之前设置（如改 opacity 丢 wallpaper）。
        """
        result = self._load_existing()
        if not isinstance(result, dict):
            result = {}
        if not isinstance(result.get("appearance"), dict):
            result["appearance"] = {}
        appearance = incoming.get("appearance") if isinstance(incoming, dict) else None
        if isinstance(appearance, dict):
            for k in self._DEFAULTS["appearance"]:
                if k in appearance and appearance[k] is not None:
                    result["appearance"][k] = appearance[k]
        # 补缺: 已有值优先, 若也没有则补默认值
        for k in self._DEFAULTS["appearance"]:
            if k not in result["appearance"]:
                result["appearance"][k] = self._DEFAULTS["appearance"][k]
        return result

    def _load_existing(self) -> dict:
        """读取已有的 settings.json, 不存在或损坏返回空 dict"""
        if not self.settings_file.exists():
            return {}
        try:
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}


class APIHandler(BaseHTTPRequestHandler):
    """REST API handler"""

    memory = MemoryAdapter()
    task = TaskAdapter()
    experiment = ExperimentAdapter()
    settings = SettingsAdapter()

    def log_message(self, format, *args):
        """简洁日志"""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]}")

    def _local_origin(self) -> str | None:
        """C2 (2026-08-06): 计算允许的 CORS Origin — 只授权本地前端。

        返回允许的 origin (供 ACAO header) 或 None (不授权 → 浏览器读不到响应)。
        曾全局 '*' → 任何网页可 fetch() 读本地 API 响应 (token/文件, 见 C1/C3/C5 RCE 链)。
        规则:
          - 无 Origin (同源/非浏览器) → 允许默认本地
          - http/https Origin 且 host ∈ {127.0.0.1, localhost} → 回显
          - 非标准协议 (oc:// / file:// / null 等 Electron/桌面壳) → 回显
            (服务器只监听 127.0.0.1, 能连上的都是本机进程)
          - 远端 http/https Origin (evil.com) → 拒绝
        """
        origin = self.headers.get("Origin", "")
        if not origin:
            return "http://127.0.0.1"
        # Electron / desktop shells use custom protocols (oc://, file://, etc.)
        # These can only originate from a local desktop app → safe to allow.
        scheme = origin.split("://")[0] if "://" in origin else ""
        if scheme and scheme not in ("http", "https"):
            return origin
        host = (origin.split("//")[1] if "//" in origin else origin).split(":")[0]
        if host in _LOCAL_ORIGIN_HOSTS:
            return origin
        return None

    def _send_cors(self) -> None:
        """设置 CORS header (调用于 send_header 之后 / end_headers 之前)。"""
        origin = self._local_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)

    def _is_local_request(self) -> bool:
        """C1/C8: 请求是否本地发起 (无 Origin 或 127.0.0.1/localhost)。"""
        return self._local_origin() is not None

    def _check_csrf_guard(self) -> bool:
        """C2: 副作用端点 CSRF 防护 — 非本地且无 token → 403 并返回 False。

        调用方: if not self._check_csrf_guard(): return
        """
        if _authenticate(self.headers) is not None:
            return True
        if self._is_local_request():
            return True
        self._send_json({"error": "未授权: 需 X-Agent-Token 或本地请求 (C2 CSRF 防护)"}, 403)
        return False

    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._send_cors()  # C2: 不再全局 '*'
        # M2 (2026-08-06): 安全 header — 防 MIME 嗅探 + 点击劫持
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_sse(self):
        """S6 (2026-08-05): Server-Sent Events — 前端订阅, state 指纹变化即推 `data: changed`。

        指纹 1s 检测一次 (低成本 mtime/条目数), 变化才推; 客户端断开 (BrokenPipe) 退出。
        ThreadingHTTPServer 每连接一线程, 长连不阻塞其他请求。
        """
        # H4 (2026-08-06): SSE 连接上限 — 曾无限连接每连接一线程永不超时 → 线程 DoS
        if not _sse_enter():
            return self._send_json({"error": "too many SSE connections"}, 503)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._send_cors()  # C2: 不再全局 '*'
            self.end_headers()
            last: str | None = None
            while True:
                try:
                    fp = _state_fingerprint()
                    if fp != last:
                        last = fp
                        self.wfile.write(b"data: changed\n\n")
                        self.wfile.flush()
                    time.sleep(1.0)
                except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                    break  # 客户端断开
                except Exception:
                    print(f"[api_server] Daemon SSE poll error (non-fatal): {traceback.format_exc()}", file=sys.stderr)
                    time.sleep(1.0)
                    continue
        finally:
            _sse_leave()

    # ── N9 (2026-08-05): v2.0 Interaction Layer API — Group 对话视图 + Event Stream ──

    def _handle_v2_groups(self):
        """GET /api/v2/groups — Group 列表 (39 : 一个 Group = 一个 Manager 自治边界)。"""
        try:
            registry = get_agent_registry()
            # P3-14 (2026-08-06): skip_tokens=True — 高频 GET 端点不需要回填 token;
            #   曾每次 reload 对全量 agent issue_token (JSON 读+写+锁) → 写放大。
            registry.reload(skip_tokens=True)
        except Exception as e:  # Registry 不可用 → 兜底只回 main group
            return self._send_json({"groups": [{
                "id": "main", "name": "Main", "manager_id": "main",
                "worker_count": 0, "status": ""}], "error": str(e)})
        groups: dict[str, dict] = {"main": {
            "id": "main", "name": "Main", "manager_id": "main",
            "worker_count": 0, "status": ""}}
        for a in registry.list_agents():
            gid = a.manager_id or "main"
            if gid not in groups:
                mgr = registry.get(gid)
                groups[gid] = {
                    "id": gid,
                    "name": (mgr.name if mgr else gid),
                    "manager_id": gid,
                    "worker_count": 0,
                    "status": (mgr.status.value if mgr else ""),
                }
            groups[gid]["worker_count"] += 1
        return self._send_json({"groups": list(groups.values())})

    def _handle_v2_sessions(self, params):
        """GET /api/v2/sessions — 最近会话列表 (②b 2026-08-15 去 OpenCode 化: home 对话目录数据源)。

        数据源 = state/sessions/*.json (持久 session, 54 §A: 每 agent 一个全量
        消息快照, 文件 mtime = 最后活跃) + AgentRegistry (agent → template/
        project/status)。标题 = 首条 user 消息 (剥 "[任务派发 from …]" 前缀)。
        参数: project=<名> 过滤 / limit=<n> 上限。
        """
        import re as _re
        state_dir = PROJECT_ROOT / "state" / "sessions"
        agents: dict[str, Any] = {}
        registry_ok = False
        try:
            registry = get_agent_registry()
            registry.reload(skip_tokens=True)
            agents = {a.id: a for a in registry.list_agents()}
            registry_ok = True
        except Exception:
            pass
        out: list[dict] = []
        if state_dir.is_dir():
            for f in sorted(state_dir.glob("*.json"),
                            key=lambda p: p.stat().st_mtime, reverse=True):
                stem = f.stem
                if stem.endswith((".tmp", ".bak", ".bak2")):
                    continue
                # 文件名还原 agent id (':', Windows 非法 → '_'; 旧格式 role_N 直接是 stem)
                cands = [stem]
                if "_" in stem:
                    cands.append(stem.replace("_", ":"))
                agent = next((agents[c] for c in cands if c in agents), None)
                # registry 有匹配 → 权威 id; registry 正常但无匹配 → 用 stem
                # (旧格式 role_N 文件名); registry 挂 → 解码形式 (当前全为新格式含 ':')
                if agent:
                    agent_id = agent.id
                elif registry_ok:
                    agent_id = cands[0]
                else:
                    agent_id = cands[-1] if len(cands) > 1 else cands[0]
                title = agent_id
                nmsg = 0
                try:
                    msgs = json.loads(f.read_text(encoding="utf-8"))
                    if isinstance(msgs, list):
                        nmsg = len(msgs)
                        for m in msgs:
                            if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                                t = str(m["content"]).strip()
                                t = _re.sub(r"^\[[^\]]*\]\s*", "", t)
                                t = _re.sub(r"^【[^】]*】\s*", "", t)
                                title = t[:80] + ("…" if len(t) > 80 else "")
                                break
                except Exception:
                    pass
                out.append({
                    "id": agent_id,
                    "title": title,
                    "project": getattr(agent, "project", "") if agent else "",
                    "template": getattr(agent, "template_id", "") if agent else "",
                    "status": (agent.status.value if agent and getattr(agent, "status", None) else ""),
                    "updated_at": datetime.fromtimestamp(f.stat().st_mtime)
                                  .isoformat(timespec="seconds"),
                    "message_count": nmsg,
                })
        proj = params.get("project")
        if proj:
            out = [s for s in out if s["project"] == proj or proj in s["id"]]

        #   terminated 重复实例、空会话 (memory-manager 收条 0 条) — 过滤:
        #   terminated / 无消息 恒过滤; 未知模板 (registry 不认识的旧文件) 仅
        #   registry 可用时过滤 (registry 挂 → 全量展示兜底, 不做误杀)
        out = [s for s in out if s["status"] != "terminated" and s["message_count"] > 0]
        if registry_ok:
            out = [s for s in out if s["template"]]
        try:
            limit = min(int(params.get("limit", 200)), 500)
        except (TypeError, ValueError):
            limit = 200
        return self._send_json({"sessions": out[:limit]})

    def _handle_v2_sessions_delete(self, raw_id: str):
        """DELETE /api/v2/sessions/<id> — 删除会话 (②b: 清持久 session 文件)。"""
        from urllib.parse import unquote
        agent_id = unquote(raw_id)
        state_dir = PROJECT_ROOT / "state" / "sessions"
        if not agent_id:
            return self._send_json({"error": "missing session id"}, 400)
        path = state_dir / f"{agent_id.replace(':', '_')}.json"
        if not path.exists():
            return self._send_json({"error": f"session 不存在: {agent_id}"}, 404)
        try:
            path.unlink()
            # 顺带清原子写残留
            tmp = path.with_suffix(".json.tmp")
            if tmp.exists():
                tmp.unlink()
            return self._send_json({"ok": True, "id": agent_id})
        except OSError as exc:
            return self._send_json({"error": str(exc)}, 500)

    def _handle_v2_daemon_health(self):
        """GET /api/v2/daemon/health — R11 daemon 心跳检测 (2026-08-07)。

        读取 state/daemon.pid (R12: 与锁分离, 无锁冲突), 检查进程是否存活。
        前端轮询此端点 (每 5s)，daemon 死 → 显示警告条。
        """
        from pathlib import Path
        state_dir = Path(__file__).resolve().parents[2] / "state"
        pid_path = state_dir / "daemon.pid"
        if not pid_path.exists():
            return self._send_json({"ok": False, "reason": "daemon pid file not found"})
        try:
            pid_str = pid_path.read_text(encoding="utf-8").strip()
            pid = int(pid_str)
        except (ValueError, OSError):
            return self._send_json({"ok": False, "reason": "daemon pid file unreadable"})
        # 检查 PID 是否存活
        import os as _os
        try:
            if _os.name == "nt":
                import ctypes
                import ctypes.wintypes
                PROCESS_QUERY_INFORMATION = 0x0400
                SYNCHRONIZE = 0x00100000
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | SYNCHRONIZE, False, pid)
                if handle == 0 or handle is None:
                    return self._send_json({"ok": False, "reason": f"PID {pid} not found (daemon dead)"})
                exit_code = ctypes.wintypes.DWORD()
                kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                kernel32.CloseHandle(handle)
                if exit_code.value != 259:  # STILL_ACTIVE
                    return self._send_json({"ok": False, "reason": f"PID {pid} exited (code {exit_code.value})"})
            else:
                _os.kill(pid, 0)
        except (OSError, PermissionError):
            return self._send_json({"ok": False, "reason": f"PID {pid} not found (daemon dead)"})
        except Exception as exc:
            return self._send_json({"ok": False, "reason": f"health check error: {exc}"})
        import stat as _stat
        try:
            st = pid_path.stat()
            since = datetime.fromtimestamp(st.st_mtime).isoformat()
        except OSError:
            since = "unknown"
        return self._send_json({"ok": True, "pid": pid, "since": since})

    def _handle_v2_events_search(self, params):
        """GET /api/v2/events/search — F14: 全文搜索消息内容。

        query: q=<keyword> (必填) / group=<group_id> (可选过滤) / limit=<1-200> (缺省 50)
        """
        q = params.get("q", "").strip()
        if not q:
            return self._send_json({"error": "缺少 q 参数"}, 400)
        try:
            limit = max(1, min(int(params.get("limit", 50)), 200))
        except ValueError:
            limit = 50
        grp = params.get("group", "").strip() or None
        bus = get_event_bus()
        results = bus.search(q, group=grp, limit=limit)
        return self._send_json({"results": results, "query": q})

    def _handle_v2_events(self, params):
        """GET /api/v2/events — Group 事件流查询 (Group 对话视图后端, 轮询兜底)。

        query: group=<group_id> (缺省=全部) / after=<seq|evt_xxxx> / limit=<1-200> (缺省 50)
               before=<seq> (D14: 上滑加载更早, 返回 id < before 的事件)
               order=<asc|desc> (D14: desc=最新在前, 默认 asc)。
        """
        group = params.get("group", "")
        after = _parse_event_seq(params.get("after", ""))
        # M10: before_seq 也支持 evt_xxxx 格式 (与 after 一致, 此前只接受纯整数)
        before_seq_raw = _parse_event_seq(params.get("before", ""))
        before_seq = before_seq_raw if before_seq_raw > 0 else None
        order = params.get("order", "asc")
        if order not in ("asc", "desc"):
            order = "asc"
        try:
            limit = int(params.get("limit", 50))
        except ValueError:
            limit = 50
        limit = max(1, min(limit, 200))
        if group:
            members = _group_members(get_agent_registry(), group)
        else:
            members = None
        evts = get_event_bus().list_events(after_seq=after, group_members=members,
                                           limit=limit, before_seq=before_seq, order=order,
                                           include_deltas=False,
                                           project=_normalize_project(str(params.get("project") or "")))
        return self._send_json({"events": [_event_to_dict(e) for e in evts], "count": len(evts)})

    def _handle_workflow_events(self, params):
        """GET /api/workflow/events — Workflow 面板数据源 (2026-08-09 用户拍板)。

        从 event_bus.db 拉 **tool 调用 + 关键事件** (弃 OpenCode session 数据源 —
        自研 agent 的工具调用全在 bus, 不写 OpenCode 会话)。
        统一字段: agent / event_type / tool / status / elapsed_ms / created / payload。
        query: limit=<1-500> (缺省 300) / agent=<id> (可选过滤)。
        """
        try:
            limit = int(params.get("limit", 300))
        except ValueError:
            limit = 300
        limit = max(1, min(limit, 500))
        agent_filter = params.get("agent", "")
        bus = get_event_bus()
        evts = bus.list_events(after_seq=0, limit=limit * 4, order="desc", include_deltas=False,
                               project=_normalize_project(str(params.get("project") or "")))
        # 工作流相关: tool_start/tool_result + 关键事件 (agent_report/system_event/agent_delegate/human_request/agent_interrupted)

        #   MEMORY_SUMMARY_ACK — memory 汇报/入库进 Workflow 面板 (前端 EVENT_LABEL 同步)。
        WATCH_EVENT_TYPES = {"tool_start", "tool_result", "agent_report", "system_event",
                             "agent_delegate", "human_request", "agent_interrupted",
                             "MEMORY_SUMMARY", "MEMORY_SUMMARY_ACK"}
        items = []
        for e in evts:
            pl = e.payload if isinstance(e.payload, dict) else {}

            #   已被 to_bus_event pop (两层系统, 域类型在 type 列)。曾 protocol_type
            #   优先 → MEMORY_SUMMARY / tool_start / tool_result 全部显示成
            #   "system_event" (空 target 的系统事件刷屏)。改域类型优先:
            #   记忆汇报/工具调用恢复各自卡片, 只剩真正的 system_event 落兜底。
            et = str(pl.get("event_type") or getattr(e, "type", "") or getattr(e, "protocol_type", "") or "")
            if et not in WATCH_EVENT_TYPES:
                continue
            source = str(getattr(e, "source", "") or "")
            if agent_filter and source != agent_filter:
                continue

            #   噪音, 如前端发的通用系统事件) 不进工作流 — 域事件 (MEMORY_SUMMARY /
            #   tool_start 等) 不受影响, 有 target 的系统事件也保留。
            if et == "system_event" and not (getattr(e, "target", "") or ""):
                continue
            # 状态: tool_result 看 success; tool_start = running; 其余事件 = info
            success = pl.get("success")
            if et == "tool_start":
                status = "running"
            elif et == "tool_result":
                status = "success" if success else "failed"
            else:
                status = "info"
            items.append({
                "id": getattr(e, "id", ""),
                "agent": source,
                "event_type": et,
                "tool": str(pl.get("tool") or ""),
                "status": status,
                "elapsed_ms": int(pl.get("elapsed_ms") or 0),
                "created": getattr(e, "ts", "") or "",
                "seq": getattr(e, "seq", 0),
                "payload": pl,
                # collab/task 归属 (payload 里有则带)
                "collab_id": str(pl.get("collab_id") or "") or None,
                "task_id": str(pl.get("task_id") or "") or None,
            })
            if len(items) >= limit:
                break
        return self._send_json({"events": items, "count": len(items)})

    def _handle_v2_events_stream(self):
        """GET /api/v2/events/stream — SSE 实时推送 StandardEvent 流。

        区别于 S6 /api/events (changed 指纹): 本端点推完整事件 JSON,

        客户端断开 (BrokenPipe) 退出。
        query: group=<group_id> (可选, 限定某 Group 视图) / after=<seq> (可选, M4: 断线重连续传)。
        """
        params = self._query_params()
        group = params.get("group", "")
        members = _group_members(get_agent_registry(), group) if group else None
        # H4 (2026-08-06): SSE 连接上限 — 曾无限连接每连接一线程 → 线程 DoS
        if not _sse_enter():
            return self._send_json({"error": "too many SSE connections"}, 503)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._send_cors()  # C2: 不再全局 '*'
            self.end_headers()
            # M4 (2026-08-06): 支持 ?after=<seq> — 断线重连从上次 seq 续传, 不再重播全量历史。
            last_seq = _parse_event_seq(params.get("after", ""))
            while True:
                try:
                    for evt in get_event_bus().list_events(after_seq=last_seq,
                                                           group_members=members, limit=50,
                                                           include_deltas=True,
                                                           project=_normalize_project(str(params.get("project") or ""))):
                        if evt.seq <= last_seq:
                            continue
                        data = json.dumps(_event_to_dict(evt), ensure_ascii=False)
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                        last_seq = evt.seq
                    self.wfile.flush()
                    time.sleep(0.5)
                except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                    break  # 客户端断开
                except Exception:

                    #   _event_to_dict/json.dumps/wfile.write 中任何未预期异常都曾导致

                    #   现在兜底捕获 → log + continue → 单条事件异常不杀线程。
                    print(f"[api_server] SSE stream poll error (non-fatal): {traceback.format_exc()}", file=sys.stderr)
                    time.sleep(1.0)  # 异常后稍长冷却, 防高频错误日志洪水
                    continue
        finally:
            _sse_leave()

    def _handle_v2_post_message(self):
        """POST /api/v2/messages — 人发消息 (L4 入口, 01 )。

        body: {content, target?, priority?, reply_to?, extra?}
          content  — 必填, 人的原始输入
          target   — group_id | agent_id (缺省 "main"; 人消息 priority=3)
        → StandardEvent(human_request) → System Bus (publish_standard)
        → Group Bus → Agent 主循环 → 回复 (v2.0 第一条链 HTTP 入口)。
        """
        if not self._check_csrf_guard(): return  # P1 (2026-08-06): 第十二轮补 CSRF
        body = self._read_body()
        content = str(body.get("content") or "").strip()

        #   曾 400 "content 必填" → 图片输入被拦截。files 非空时放行。
        files = body.get("files")
        has_files = isinstance(files, list) and len(files) > 0
        if not content and not has_files:
            return self._send_json({"error": "content 必填"}, 400)
        # B8 (2026-08-06): 组名 → Manager id 解析 — 前端传 target="coding" 时解析成
        #   coding_1, 消息直达该 Group Bus 消费者 (不再走 L3 广播虚空)。

        project = _normalize_project(str(body.get("project") or ""))
        target = _resolve_group_target(
            get_agent_registry(), str(body.get("target") or "main").strip(),
            project=project)

        #   全局 main_1 与项目 main 并列, 用户点错) → target=main_1 + project=P →
        #   全局 main 严格过滤 (只收 project='') → 消息掉虚空 pending 永不回复。
        #   兜底: 项目上下文 + target 无效 (不存在/全局 main 已删) → 重定向到项目 main。
        #   全局 main/planner/memory_manager 已删 (用户拍板) — 旧前端缓存可能仍持有。

        #   (例: main_2 = E2E_TEST_PROJ_A 的 main, 前端 selection 残留) + 消息 proj=P
        #   → 隔离模板严格按项目过滤 → 消息掉虚空无人回复。补条件: 隔离模板
        #   (main/planner/memory_manager) 的 project ≠ 消息 project → 也重定向。
        #   全局 worker (coding/research/experiment) 不在此列 — 跨项目复用是设计。
        if project:
            reg = get_agent_registry()
            try:
                ta = reg.get(target)
                wrong_project = (ta is not None
                                 and ta.template_id in ISOLATED_TEMPLATES
                                 and (getattr(ta, "project", "") or "") != project)
                if ta is None or wrong_project:
                    redirected = _resolve_group_target(reg, "main", project=project)
                    if redirected and redirected != "main" and redirected != target:
                        target = redirected
            except Exception:
                pass
        try:
            priority = int(body.get("priority") or 3)
        except (TypeError, ValueError):
            return self._send_json({"error": "priority 需为整数 (1-5)"}, 400)
        if not (1 <= priority <= 5):
            return self._send_json({"error": "priority 需在 1-5"}, 400)
        payload = {"content": content}
        # U6 (2026-08-06): 透传 files 数组 → StandardEvent payload → 前端 D9 图片预览
        files = body.get("files")
        if isinstance(files, list) and files:
            payload["files"] = files
        extra = body.get("extra")
        if isinstance(extra, dict):
            payload.update(extra)

        #   main/planner/memory_manager (daemon sync_agent_pool 下一 tick 接管)。
        if project:
            try:
                ensure_project_agents(get_agent_registry(), project)
            except Exception:
                pass  # 注册失败不阻塞消息投递 (消息仍按 project 过滤, 等全局 main 或重试)
        se = StandardEvent(source="human", target=target, type=ProtoType.human_request,
                           priority=priority, payload=payload, reply_to=body.get("reply_to"),
                           project=project)
        evt = get_event_bus().publish_standard(se)
        return self._send_json({"ok": True, "event_id": evt.id, "seq": evt.seq,
                                "target": target, "protocol_type": "human_request"}, 201)

    @staticmethod
    def _exec_agent_history(args: dict) -> str:
        """ Sub-Chat agent_history 工具 (2026-08-08 用户要求):
        直接读本地 event_bus.db (对话记录持久化), 返回主对话最近对话消息。"""
        try:
            from src.events.sqlite_bus import SQLiteEventBus
            bus = SQLiteEventBus(db_path=str(PROJECT_ROOT / "state" / "event_bus.db"))

            #   曾 limit=60 含大量 agent_delta → 对话消息只读到 1 条
            evts = bus.list_events(after_seq=0, limit=200, order="desc",
                                   include_deltas=False)
            lines: list[str] = []
            for e in reversed(evts):
                if getattr(e, "protocol_type", None) in ("human_request", "agent_report"):
                    c = (e.payload or {}).get("content", "")
                    if c:
                        who = "用户" if getattr(e, "source", "") == "human" \
                            else f"agent({getattr(e, 'source', '?')})"
                        lines.append(f"{who}: {str(c)[:200]}")
            limit = max(1, min(int(args.get("limit", 10) or 10), 50))
            return "\n".join(lines[-limit:]) or "(无对话历史)"
        except Exception as exc:
            return f"读取失败: {_sanitize_error(exc)}"

    def _handle_chat_complete(self):
        """POST /api/chat/complete — 46  Sub-Chat 专用，直接调 DeepSeek，不走 System Bus。


           Sub-Chat 保持纯 Chatbot 不走 bus, 但 LLM 可主动调用工具读取主对话历史
           (取代前端注入上下文, agent 按需查询)。
        """
        if not self._check_csrf_guard(): return  # P1 (2026-08-06): 第十二轮补 CSRF
        body = self._read_body()
        messages_raw = body.get("messages", [])
        stream = body.get("stream", False)

        #   mode=normal (普通对话) = 独立纯聊天 → 只要 web_search 联网;
        #   默认 (Sub-Chat) = 主对话子对话 → agent_history 读主对话历史 + web_search。
        mode = str(body.get("mode") or "")
        tools = [WEB_SEARCH_SCHEMA] if mode == "normal" else [AGENT_HISTORY_SCHEMA, WEB_SEARCH_SCHEMA]

        #   None → 默认 flash
        model = str(body.get("model") or "") or None

        #   → DeepSeek API 400 ("passed deepseek/deepseek-v4-pro") → 剥 provider 前缀

        #   provider 的 base_url/key 调 (曾固定 DeepSeekService 调 → 用 deepseek key 调
        #   gemini 模型 400)。provider_id 走 ProviderStore 配置 (provider 抽象)。
        provider_id = None
        if model and "/" in model:
            provider_id, model = model.split("/", 1)[0], model.split("/", 1)[1]

        from src.deepseek.service import DeepSeekService
        from src.model_adapter.base import ModelMessage
        service = DeepSeekService(provider_id=provider_id or None)

        # 转换 raw dicts → ModelMessage
        msgs = [ModelMessage(role=m.get("role", "user"), content=m.get("content", "")) for m in messages_raw if isinstance(m, dict)]

        try:
            # ── tool-call loop: web_search 联网 (+ Sub-Chat: agent_history 读主对话历史) ──
            for _round in range(3):
                resp = service.complete(msgs, tools=tools, model=model)
                if not resp.tool_calls:
                    break
                msgs.append(ModelMessage(role="assistant", content=resp.content or "",
                                         tool_calls=resp.tool_calls))
                for tc in resp.tool_calls:
                    args = tc.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            import json as _json
                            args = _json.loads(args or "{}")
                        except Exception:
                            args = {}
                    tool_name = str(tc.get("name") or "")
                    if tool_name == "web_search":
                        result = _exec_web_search(args)
                    else:
                        result = self._exec_agent_history(args)
                    msgs.append(ModelMessage(role="tool", content=result,
                                             tool_call_id=str(tc.get("id", ""))))
            else:
                # 达到 max_rounds 仍调工具 → 放弃工具, 直接回答
                resp = service.complete(msgs, model=model)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                origin = self._local_origin()
                if origin:
                    self.send_header("Access-Control-Allow-Origin", origin)
                self.end_headers()
                import json as _json
                service.complete_stream(
                    msgs,

                    #   LLM 把工具调用文本化输出 ("<web_search>..." 原始标记可见)。
                    tools=tools,
                    on_chunk=lambda t: self.wfile.write(
                        f"data: {_json.dumps({'delta': t}, ensure_ascii=False)}\n\n".encode()
                    ),

                    #   reasoning_content delta 独立事件 {reasoning} — 前端累积显示思考中/思维链
                    on_reasoning=lambda r: self.wfile.write(
                        f"data: {_json.dumps({'reasoning': r}, ensure_ascii=False)}\n\n".encode()
                    ),
                    model=model,
                )
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                return self._send_json({"content": resp.content or ""})
        except Exception as e:
            if not stream:
                # P3-12 (2026-08-06): 曾直接回显 str(e) — OSError/ValueError 的内部
                #   路径泄漏给本地攻击者探测目录结构。统一走 _sanitize_error。
                return self._send_json({"error": _sanitize_error(e), "code": 500}, 500)

            #   SSE 连接悬挂/重置 → 前端 fetch 拒绝 → "fail to fetch" (用户实测全模型)。
            #   现在发 SSE 错误事件 + [DONE] (含 sanitize 后错误信息), 前端能读流式错误。
            try:
                import json as _json2
                self.wfile.write(
                    f"data: {_json2.dumps({'error': _sanitize_error(e)}, ensure_ascii=False)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            except Exception:
                pass  # 写错误事件也失败 → 连接已断, 静默

    def _handle_v2_abort(self):
        """POST /api/v2/messages/abort?group= — F6 打断/停止当前生成。


        daemon 转发 → AgentLoop.preempt() → stop_signal.set() →
        InteractionLoop 每轮开头检查 → 红灯停。不做中途强制杀流。
        """
        if not self._check_csrf_guard(): return  # P1 (2026-08-06): 第十二轮补 CSRF
        params = self._query_params()
        group = params.get("group", "main")
        se = StandardEvent(source="frontend", target=group, type=ProtoType.system_event,
                           priority=5, payload={"event_type": "preempt", "action": "abort"})
        evt = get_event_bus().publish_standard(se)
        return self._send_json({"ok": True, "event_id": evt.id, "group": group})

    def _handle_v2_events_ack(self):
        """POST /api/v2/events/ack — P-3 (2026-08-06): 丢弃 poison 事件。

        body: {event_id: "evt_0042", action: "discard"}
        曾前端 Request 面板"丢弃"按钮调此端点但后端不存在 → POST 被 _handle_v2_post_event
        误吞 (把 {event_id, action} 当事件发布) → 丢弃无效。现补上, 只丢弃 poison 上报事件。
        """
        if not self._check_csrf_guard():
            return
        try:
            body = self._read_body()
        except Exception:
            return self._send_json({"error": "body 需为 JSON"}, 400)
        event_id = str(body.get("event_id") or "")
        action = str(body.get("action") or "")
        if action not in ("discard", "retry"):
            return self._send_json({"error": f"不支持的 action: {action!r} (仅 discard/retry)"}, 400)
        if not event_id:
            return self._send_json({"error": "缺少 event_id"}, 400)
        bus = get_event_bus()


        if action == "retry":
            raw_type = str(body.get("raw_type") or "").strip()
            if not raw_type:
                return self._send_json({"error": "retry 需 raw_type (修复后的事件类型)"}, 400)
            # 找到 poison 事件 → 提取原始 corrupt 事件 → 以修正类型重发
            raw_events = bus.list_events(after_seq=0, limit=200)
            poison_evt = None
            for evt in raw_events:
                if getattr(evt, "id", "") == event_id:
                    poison_evt = evt
                    break
            if poison_evt is None:
                return self._send_json({"error": f"poison 事件不存在: {event_id}"}, 404)
            pl = getattr(poison_evt, "payload", None) or {}
            if isinstance(pl, str):
                try: pl = json.loads(pl)
                except Exception: pl = {}
            raw_event_id = pl.get("raw_event_id", "")
            # 找到原始 corrupt 事件 → 以修正类型重发
            if raw_event_id:
                for evt in raw_events:
                    if getattr(evt, "id", "") == raw_event_id:
                        from src.events.types import make_event
                        new_evt = make_event(
                            raw_type,
                            source=getattr(evt, "source", "unknown"),
                            payload=getattr(evt, "payload", {}) if isinstance(getattr(evt, "payload", None), dict) else {},
                            priority=getattr(evt, "priority", 3),
                            target=getattr(evt, "target", None),
                        )
                        bus.publish(new_evt)
                        break
            # 丢弃 poison 事件
            bus.discard_event(event_id)
            return self._send_json({"ok": True, "retried": event_id, "raw_type": raw_type, "code": 200})

        # action == "discard"
        ok = bus.discard_event(event_id)
        return self._send_json({"ok": ok, "discarded": event_id, "code": 200})

    def _handle_v2_post_event(self):
        """POST /api/v2/events — 通用 StandardEvent 发布 (Agent/工具/外部)。

        body: {type?, source?, target?, priority?, payload?, reply_to?}
          type     — 协议类型 (7 个, 缺省 system_event); 域事件放 payload.event_type
          source   — 缺省 = 调用者身份 (带 token) 或 "human"

        跨 Group 控制校验: bus 配 agent_resolver 时越级控制事件被拒 (N2/N10)。
        """

        if not self._check_csrf_guard():
            return
        caller = _authenticate(self.headers)
        body = self._read_body()
        if caller is None:

            #   source 注入 TASK_PHASE_COMPLETE/AGENT_FAILED 等域事件伪造 (冒充 main/worker)。
            #   人消息走 /api/v2/messages (source="human" 固定), 此端点供 Agent/工具/外部用。
            source = "anonymous"
        else:
            source = str(body.get("source") or caller)
            if caller != "main" and source != caller:
                return self._send_json(
                    {"error": f"权限拒绝: {caller} 不能以 {source} 身份发布 (S8 会话身份)"}, 403)
        raw_type = str(body.get("type") or "system_event")
        try:
            ptype = ProtoType(raw_type)
        except ValueError:
            return self._send_json(
                {"error": f"未知协议类型: {raw_type} "
                          f"(7 个: {[e.value for e in ProtoType]})"}, 400)
        try:
            priority = int(body.get("priority") or 3)
        except (TypeError, ValueError):
            return self._send_json({"error": "priority 需为整数 (1-5)"}, 400)
        if not (1 <= priority <= 5):
            return self._send_json({"error": "priority 需在 1-5"}, 400)
        pl = body.get("payload")
        se = StandardEvent(source=source, target=body.get("target"),
                           type=ptype, priority=priority,
                           payload=pl if isinstance(pl, dict) else {},
                           reply_to=body.get("reply_to"))
        try:
            evt = get_event_bus().publish_standard(se)
        except Exception as exc:  # 29 校验 / 跨 Group 控制拒绝
            return self._send_json({"error": str(exc)}, 422)
        return self._send_json({"ok": True, "event_id": evt.id, "seq": evt.seq,
                                "type": ptype.value}, 201)

    def _read_body(self) -> dict:
        """读取 JSON 请求体 — 42 P5-8 (2026-08-04) 显式 UTF-8 + 乱码兜底。

        曾直接 json.loads(bytes): Python 默认按 UTF-8 解码, 但 PowerShell/GBK 客户端
        发的体不是合法 UTF-8 → 中文 goal 乱码 (`??????`) 污染全链路 (planner/任务/评审/归档)。
        逐级尝试: UTF-8 → latin-1 双解码 (UTF-8 被误读为 latin-1 的 mojibake) → GBK。
        全失败 → 抛错 (调用方 500, 客户端能看到"无法解析 JSON 体")。
        """
        # H2 (2026-08-06): 大小上限 10MB + 负长度钳 0 — 曾无上限 (内存 DoS) +
        #   负数 Content-Length 读挂线程。
        try:
            length = max(0, int(self.headers.get("Content-Length", 0)))
        except (TypeError, ValueError):
            length = 0
        if length == 0:
            return {}
        if length > _MAX_BODY_BYTES:
            raise ValueError(f"请求体过大 (> {_MAX_BODY_BYTES} bytes, H2)")
        raw = self.rfile.read(length)
        # 1) 标准 UTF-8（绝大多数现代客户端 / 前端 fetch）
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        # 2) UTF-8 被误读成 latin-1 的 mojibake → 重编码 latin-1 再按 utf-8 解码
        try:
            repaired = raw.decode("latin-1").encode("latin-1").decode("utf-8")
            return json.loads(repaired)
        except (UnicodeDecodeError, UnicodeEncodeError, json.JSONDecodeError):
            pass
        # 3) GBK/GB2312（中文 Windows 传统客户端）
        try:
            return json.loads(raw.decode("gbk"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        raise ValueError(
            "无法解析 JSON 请求体（非 UTF-8 / GBK）— 请以 UTF-8 发送。"
        )

    def _query_params(self) -> dict:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        return {k: v[0] if len(v) == 1 else v for k, v in params.items()}

    def _path_parts(self) -> list[str]:
        return urlparse(self.path).path.strip("/").split("/")

    # ── Routing ──

    def do_GET(self):
        path = self._path_parts()
        params = self._query_params()

        # S6 (2026-08-05): SSE 事件推送 — 前端面板订阅, state 变化即收到 changed (替代轮询)
        if path == ["api", "events"]:
            return self._handle_sse()

        # N9 (2026-08-05): v2.0 Event Stream SSE — 推完整 StandardEvent (优先于 query 路由)
        if path == ["api", "v2", "events", "stream"]:
            return self._handle_v2_events_stream()

        try:
            # ── N9 (2026-08-05): v2.0 Interaction Layer API ──
            # /api/v2/groups — Group 列表
            if path[:3] == ["api", "v2", "groups"]:
                return self._handle_v2_groups()
            # /api/workflow/events — Workflow 面板 (2026-08-09): bus 拉 tool + 关键事件
            if path == ["api", "workflow", "events"]:
                return self._handle_workflow_events(params)
            # /api/v2/events/search — F14: 消息全文搜索
            if path == ["api", "v2", "events", "search"]:
                return self._handle_v2_events_search(params)
            # /api/v2/events — Group 事件流查询
            if path[:3] == ["api", "v2", "events"]:
                return self._handle_v2_events(params)
            # /api/v2/sessions — 最近会话列表 (②b 2026-08-15 去 OpenCode 化: home 数据源)
            if path == ["api", "v2", "sessions"]:
                return self._handle_v2_sessions(params)
            # /api/v2/path — 路径信息 (②b: 替代 opencode path config; home = 普通对话命名空间)
            if path == ["api", "v2", "path"]:
                import os as _os
                from src.paths import PROJECT_ROOT as _ROOT  # do_GET 内被局部 import 遮蔽
                return self._send_json({
                    "home": str(Path.home()),
                    "cwd": str(Path.cwd()),
                    "root": str(_ROOT),
                    "env": {k: _os.environ.get(k, "") for k in ("USERPROFILE", "HOME") if _os.environ.get(k)},
                })

            # /api/auth/main-token — 浏览器(web)前端取 main per-agent token (B4, 2026-08-06)
            #   桌面端经 Electron IPC get-agent-token 读文件; web 端无 IPC → 后端兜底。
            #   main = 人类根身份, api_server 绑 127.0.0.1 本地使用, 供 terminate/sleep 鉴权。
            if path == ["api", "auth", "main-token"]:

                #   (无 Origin 同源 / 127.0.0.1/localhost)。远端网页 (evil.com 带 Origin)
                #   请求 → 403, 且即便绕过 CORS 也读不到 (C2 不再授权远端 origin)。
                if not self._is_local_request():
                    return self._send_json({"error": "forbidden: 仅本地前端可获取"}, 403)

                #   (curl/python) 无凭据拿 root token → 冒充 main 提权。现在必须带
                #   X-Admin-Key (env AGENT_ADMIN_KEY 或 state/admin.key)。桌面 Electron
                #   走 IPC 读文件不受影响; web 兜底需在启动日志/state/admin.key 配 key。
                if self.headers.get("X-Admin-Key", "") != _get_admin_key():
                    return self._send_json(
                        {"error": "forbidden: 需 X-Admin-Key (main-token 端点已收紧, 见 10_TODO)"}, 403)
                try:
                    from src.agent.tokens import main_token
                    token = main_token()
                    if token is None:
                        return self._send_json({"error": "main token 未签发"}, 404)
                    return self._send_json({"token": token})
                except Exception as exc:
                    return self._send_json({"error": str(exc)}, 500)

            # /api/memory/list
            if path[:3] == ["api", "memory", "list"]:
                if "level" in params:
                    try:
                        level = int(params["level"])
                    except ValueError:
                        return self._send_json({"error": "Invalid 'level' param"}, 400)
                else:
                    level = None
                if "limit" in params:
                    try:
                        limit = int(params["limit"])
                    except ValueError:
                        return self._send_json({"error": "Invalid 'limit' param"}, 400)
                else:
                    limit = 200
                entries = self.memory.list_entries(
                    project=params.get("project", ""),
                    level=level,
                    search=params.get("search", ""),
                    limit=limit,
                )
                return self._send_json(entries)

            # /api/memory/stats
            if path[:3] == ["api", "memory", "stats"]:
                return self._send_json(self.memory.stats(params.get("project", "")))


            if path[:3] == ["api", "settings"]:
                return self._send_json(self.settings.get())

            # /api/wallpaper?path=<本地图> — 38 W1: 壁纸本地图服务 (CORS + Content-Type)
            # 前端渲染 oc:// 下无法直接 url(file://)，由本端转发字节
            if path[:2] == ["api", "wallpaper"]:
                import mimetypes
                target = params.get("path", "").strip()
                if not target:
                    return self._send_json({"error": "invalid path"}, 404)
                p = Path(target)
                if not p.is_file():
                    return self._send_json({"error": "invalid path"}, 404)

                #   下载 (窃 .env 含 DEEPSEEK_API_KEY / state/agent_tokens.json) + CORS *。
                if p.suffix.lower() not in _WALLPAPER_EXTS:
                    return self._send_json({"error": "not an image"}, 400)
                try:
                    if p.stat().st_size > _WALLPAPER_MAX_BYTES:
                        return self._send_json({"error": "file too large"}, 413)
                except OSError:
                    return self._send_json({"error": "read failed"}, 500)
                try:
                    data = p.read_bytes()
                    ctype = mimetypes.guess_type(target)[0] or "application/octet-stream"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self._send_cors()  # C2: 不再全局 '*'
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return  # 已手动写响应
                except OSError:
                    return self._send_json({"error": "read failed"}, 500)

            # /api/memory/search?q=&project=&limit= — 38 C1: 曾 404 (搜索只在 list?search=)
            if path[:3] == ["api", "memory", "search"]:
                q = params.get("q", params.get("search", ""))
                if not q:
                    return self._send_json({"error": "q 必填"}, 400)
                try:
                    limit = int(params.get("limit", 50))
                except ValueError:
                    limit = 50
                entries = self.memory.list_entries(
                    project=params.get("project", ""),
                    search=q, limit=limit,
                )
                return self._send_json({"query": q, "count": len(entries), "results": entries})

            # /api/task/list
            if path[:3] == ["api", "task", "list"]:
                return self._send_json(self.task.list_tasks(
                    project=params.get("project", ""),
                    status=params.get("status", ""),
                    priority=params.get("priority", ""),
                ))

            # /api/task/stats
            if path[:3] == ["api", "task", "stats"]:
                return self._send_json(self.task.stats(params.get("project", "")))

            # /api/experiment/list
            if path[:3] == ["api", "experiment", "list"]:
                return self._send_json(self.experiment.list_experiments(
                    project=params.get("project", ""),
                    status=params.get("status", ""),
                ))

            # /api/experiment/stats
            if path[:3] == ["api", "experiment", "stats"]:
                return self._send_json(self.experiment.stats(params.get("project", "")))

            # /api/collab/list — 协作任务列表 (39 MA11 前端协作中心)

            if path[:3] == ["api", "collab", "list"]:
                return self._send_json(get_collaborator().list_collabs(
                    project=params.get("project", "")))

            # /api/collab/pending — 待人类确认的协作 (39 MA3 前端轮询确认面板)
            if path[:3] == ["api", "collab", "pending"]:
                return self._send_json(get_collaborator().pending_confirmations())

            # /api/collab/<id> — 单个协作详情
            if len(path) >= 3 and path[:2] == ["api", "collab"]:
                collab = get_collaborator().get_collab(path[2])
                if collab is None:
                    return self._send_json({"error": f"collab not found: {path[2]}"}, 404)
                return self._send_json(collab)


            if path[:3] == ["api", "agent", "list"]:
                try:
                    registry = get_agent_registry()
                except Exception as e:  # Registry 不可用 (DB 缺失等) → 空列表不崩溃
                    return self._send_json({"agents": [], "error": str(e)})
                status = params.get("status", "") or None
                # B5 (2026-08-06): 默认隐藏 TERMINATED 死 agent — 前端不需要历史残渣。
                #   ?include_terminated=1 可显式带回 (调试/审计场景)。
                include_terminated = params.get("include_terminated", "").lower() in ("1", "true", "yes")
                registry.reload()
                agents = registry.list_agents(status=status,
                                              hide_terminated=not include_terminated)
                payload = []
                for a in agents:

                    #   从 checkpoint task_state 提取简短描述 (运行中: 轮次/工具)
                    action = ""
                    try:
                        ck = registry.load_checkpoint(a.id)
                        ts = (ck or {}).get("task_state") or {}
                        rounds = ts.get("rounds", 0) or 0
                        tools = ts.get("tool_calls", 0) or 0
                        if a.status.value == "running":
                            action = f"执行中·{rounds}轮" + (f"·{tools}次工具" if tools else "")
                        elif ts:
                            action = f"待命·上次{rounds}轮" + (f"·{tools}次工具" if tools else "")
                    except Exception:
                        pass
                    d = {
                        "id": a.id,
                        "template_id": a.template_id,
                        "name": a.name,
                        "role": a.role,
                        "pool": a.pool.value,
                        "manager_id": a.manager_id,
                        "status": a.status.value,
                        "capabilities": a.capabilities,
                        "model_hint": a.model_hint,
                        "created_time": a.created_time,
                        "last_active": a.last_active,
                        "wake_at": a.wake_at,
                        "project": getattr(a, "project", "") or "",
                        "current_action": action,
                    }
                    payload.append(d)
                return self._send_json({"agents": payload})


            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "inbox":
                try:
                    from src.agent.inbox import read_inbox
                    return self._send_json({"agent_id": path[2], "inbox": read_inbox(path[2], 50)})
                except Exception as exc:
                    return self._send_json({"error": str(exc)}, 500)


            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "state":
                registry = get_agent_registry()
                registry.reload()
                a = registry.get(path[2])
                if a is None:
                    return self._send_json({"error": f"agent not found: {path[2]}"}, 404)
                cp = registry.load_checkpoint(path[2])
                children = [c.id for c in registry.list_agents() if c.manager_id == path[2]]
                payload = {
                    "id": a.id, "name": a.name, "template_id": a.template_id,
                    "role": a.role, "pool": a.pool.value, "manager_id": a.manager_id,
                    "status": a.status.value, "model_hint": a.model_hint,
                    "capabilities": a.capabilities, "last_active": a.last_active,
                    "children": children,
                }
                if cp:
                    payload["checkpoint"] = {
                        "task_state": cp.get("task_state"),
                        "todo": cp.get("todo"),
                        "key_conclusions": (cp.get("key_conclusions") or [])[:20],
                        "memory_retrieval_keys": cp.get("memory_retrieval_keys"),
                    }
                # 上下文余量 (2026-08-05): limit=模型窗口(全1M), used=最近任务 usage
                try:
                    from src.deepseek.model_capabilities import get_model_capabilities
                    _m = {"pro": "deepseek-v4-pro", "flash": "deepseek-flash",
                          "reasoner": "deepseek-reasoner"}.get(a.model_hint, "deepseek-flash")
                    limit = get_model_capabilities(_m).context_window
                    used = 0
                    if cp:
                        u = cp.get("last_task_usage") or {}
                        used = int(u.get("total_tokens") or u.get("total_cost") or 0)
                    payload["context"] = {"limit": limit, "used": used,
                                          "remaining": max(0, limit - used),
                                          "pct": round(used / limit * 100, 2) if limit else 0}
                except Exception:
                    pass
                return self._send_json(payload)


            # 前端发送带图片消息时先转文字描述, 无识图能力的模型不再"不能识别"
            if path[:3] == ["api", "visual", "analyze"]:
                image = params.get("image", "").strip()
                if not image:
                    return self._send_json({"error": "missing image"}, 400)
                result = visual_analyze_image(image, params.get("prompt", ""), params.get("model", ""))
                if "error" in result:
                    return self._send_json(result, 502)
                return self._send_json(result)



            if path[:3] == ["api", "research-kb", "list"]:
                from src.paths import PROJECT_ROOT
                kb_root = PROJECT_ROOT / "research_kb"
                if not kb_root.exists():
                    return self._send_json({"files": []})
                files = sorted(
                    p.relative_to(kb_root).as_posix()
                    for p in kb_root.rglob("*")
                    if p.is_file() and not p.name.startswith(".")
                )
                return self._send_json({"files": [f"research_kb/{f}" for f in files]})

            # /api/research-kb/read?path=research_kb/xxx.md — 读笔记内容 (Radar 查看, 路径防穿越)
            if path[:3] == ["api", "research-kb", "read"]:
                target = (self._query_params().get("path") or "").strip()
                from src.paths import PROJECT_ROOT
                kb_root = (PROJECT_ROOT / "research_kb").resolve()
                rel = target[len("research_kb/") :] if target.startswith("research_kb/") else target
                resolved = (kb_root / rel).resolve()
                if not resolved.is_relative_to(kb_root) or not resolved.is_file():
                    return self._send_json({"error": "invalid path"}, 404)
                content = resolved.read_text(encoding="utf-8", errors="replace")
                return self._send_json({"path": target, "content": content})


            # 扫描当前目录 + 上级目录 (DemoLab 等项目可能在工作区外), 去重, 当前项目根兜底
            if path[:3] == ["api", "research-kb", "projects"]:
                projects: dict[str, str] = {}
                base = Path(".").resolve()
                search_dirs = [base, base.parent, base.parent.parent]
                for search_dir in search_dirs:
                    for p in sorted(search_dir.iterdir()):
                        if not p.is_dir() or p.name.startswith((".", "_", "research_kb", "node_modules")):
                            continue
                        if p.name in projects:
                            continue
                        kb = p / "knowledge_base"
                        if kb.is_dir() or (p / "MEMORY.md").exists():
                            projects[p.name] = str(p)
                # 当前项目根兜底 (自身有 knowledge_base)
                if base.name not in projects and (base / "knowledge_base").is_dir():
                    projects[base.name] = str(base)
                return self._send_json({"projects": [{"name": n, "path": p} for n, p in projects.items()]})


            if path[:3] == ["api", "research-kb", "adopted"]:
                from src.research_radar.adopt import AdoptBridge
                bridge = AdoptBridge()
                project = (self._query_params().get("project") or "").strip()
                return self._send_json({"adopted": bridge.list_adopted(project)})

            # ── Transfer Hypothesis (33) ─────────────────────────────

            if path[:3] == ["api", "transfer", "patterns"]:
                store, _ = get_transfer_components()
                project = (self._query_params().get("project") or "").strip()
                search = (self._query_params().get("search") or "").strip()
                if project:
                    patterns = store.query_by_project(project)
                elif search:
                    patterns = store.query_by_text(search)
                else:
                    patterns = store.list_all()
                return self._send_json({"patterns": [p.to_dict() for p in patterns]})



            #    小窗 borrow 存 target_project(名字) — 路径名不匹配导致右栏永远查不到
            if path[:3] == ["api", "transfer", "hypotheses"]:
                _, loop = get_transfer_components()
                hyps = [h.to_dict() for h in loop._pending_hypotheses.values()]
                project = (self._query_params().get("project") or "").strip()
                if project:
                    pname = Path(project).name  # 路径 → 末段 = 项目名
                    hyps = [
                        h for h in hyps
                        if h.get("target_project") == project or h.get("target_project") == pname
                    ]
                return self._send_json({"hypotheses": hyps})

            # /api/v2/daemon/health — daemon 心跳检测 (前端轮询 + 诊断用)
            if path == ["api", "v2", "daemon", "health"]:
                return self._handle_v2_daemon_health()

            # /health
            if path == ["health"]:
                return self._send_json({"status": "ok", "time": datetime.now().isoformat()})
            # ②b (2026-08-15 去 OpenCode 化): opencode server-protocol 探测端点别名 —
            #   前端 ConnectionGate 探测 /global/health (v1) 与 /api/health (v2)。

            #   带数字 pid → detectServerProtocol 判 v2 (与 sidecar 时代一致)。
            if path == ["global", "health"]:
                # 不含 healthy:true → 探测不会误判 v1 (legacy 兜底仅在 v2 失败时走)
                return self._send_json({"ok": True, "status": "ok",
                                        "time": datetime.now().isoformat()})
            if path == ["api", "health"]:
                return self._send_json({
                    "healthy": True, "ok": True, "status": "ok",
                    "version": "research-agent-0.1.0",
                    "pid": os.getpid(),
                    "time": datetime.now().isoformat(),
                })

            # /api/projects/list — FF6 已纳入项目清单 (ProjectIngest state)

            #   + do_GET 内 PROJECT_ROOT 被 2175 局部 import 遮蔽 → 分支内局部导入
            if path[:3] == ["api", "projects", "list"]:
                from src.server.project_ingest import ProjectIngest
                from src.paths import PROJECT_ROOT
                ing = ProjectIngest(PROJECT_ROOT)
                return self._send_json({"projects": ing.list()})

            # /api/models — 自研模型列表 (2026-08-10 用户拍板 provider 重做:
            #   替代前端 useProviders 连 opencode server, 抛弃 opencode 全自研化)
            if path[:2] == ["api", "models"]:
                from src.server import models_api
                return self._send_json(models_api.get_models())

            # /api/fs/read?path= — ②b (2026-08-15 去 OpenCode 化): 前端文件视图读文件
            #   (曾走 opencode server 的 file.read API; 桌面为可信本地应用, 与 IPC fs 同信任级)

            #   base64 返回 (前端 pdf/图片/音视频/xlsx/docx 查看器需要) —
            #   曾一律 read_text → 二进制文件乱码, 二进制类查看器全废。


            #   提示)。二进制截断头部 2MB (截断的 pdf/视频可能解析失败 →
            #   各 viewer 有下载兜底), 文本截断 1MB。
            if path[:3] == ["api", "fs", "read"]:
                from urllib.parse import unquote
                import base64
                import mimetypes
                fp = unquote(params.get("path") or "")
                if not fp:
                    return self._send_json({"error": "path 必填"}, 400)
                p = Path(fp)
                if not p.is_file():
                    return self._send_json({"error": f"文件不存在: {fp}"}, 404)
                try:
                    size = p.stat().st_size
                    TRUNC_LIMIT = 8 * 1024 * 1024
                    TRUNC_BIN = 2 * 1024 * 1024
                    TRUNC_TEXT = 1024 * 1024
                    if size <= TRUNC_LIMIT:
                        raw = p.read_bytes()
                        truncated = False
                    else:
                        with p.open("rb") as f:
                            raw = f.read(TRUNC_BIN + 4)  # 多读 4B 供 BOM 探测
                        truncated = True

                    #   解析库 → 后端 olefile 提取文本 (成功当文本返回, 失败走
                    #   通用二进制兜底 hex dump; 超大 doc 走截断)
                    if not truncated and str(p).lower().endswith(".doc"):
                        doc_text = _extract_doc_text(p)
                        if doc_text is not None:
                            return self._send_json({"type": "text", "content": doc_text,
                                                    "encoding": "utf-16",
                                                    "format": "doc",
                                                    "path": str(p), "size": size})
                    encoding = _detect_text_encoding(raw[:8192])
                    if encoding is None:
                        mime, _ = mimetypes.guess_type(str(p))
                        resp: dict[str, Any] = {
                            "type": "binary",
                            "content": base64.b64encode(raw).decode("ascii"),
                            "mimeType": mime or "application/octet-stream",
                            "encoding": "base64",
                            "path": str(p), "size": len(raw)}
                        if truncated:
                            resp["totalSize"] = size
                            resp["truncated"] = True
                        return self._send_json(resp)
                    content = raw.decode(encoding, errors="replace")
                    if truncated:
                        content = content[:TRUNC_TEXT]
                    resp = {"type": "text", "content": content,
                            "encoding": encoding,
                            "path": str(p),
                            "size": len(content.encode("utf-8", errors="replace"))}
                    if truncated:
                        resp["totalSize"] = size
                        resp["truncated"] = True
                    return self._send_json(resp)
                except OSError as exc:
                    return self._send_json({"error": str(exc)}, 500)

            # /api/providers — provider 管理 (2026-08-10 参考 cc-switch: 全面预设 + 切换)
            #   GET: 列表 + active_id + presets (预设模板)
            if path[:2] == ["api", "providers"]:
                from src.server.provider_store import ProviderStore
                store = ProviderStore()
                return self._send_json({
                    "ok": True,
                    "providers": store.list(),
                    "active_id": store.active_id(),
                    "presets": store.presets(),
                })

            # /api/settings/agent-models — 逐 agent 模型覆盖 (2026-08-10 provider 重做)
            #   GET: overrides + upgrades + defaults(模板档位) + vision(识图) + providers
            if path[:3] == ["api", "settings", "agent-models"]:
                from src.server.agent_models import AgentModelStore
                from src.server.provider_store import ProviderStore
                ams = AgentModelStore()
                return self._send_json({
                    "ok": True,
                    "overrides": ams.overrides(),
                    "upgrades": ams.upgrades(),
                    "defaults": ams.defaults(),
                    "vision": ams.get_vision(),
                    "providers": ProviderStore().list(),
                })

            # /api/debug/* — Debug 接口 (2026-08-10 用户拍板: 替代写脚本调试)
            #   events 事件流查看 / system 系统状态 / collab 协作异常 / selfcheck 全链路自检
            if path[:2] == ["api", "debug"]:
                from src.server import debug_api
                sub = path[2] if len(path) > 2 else ""
                if sub == "events":
                    return self._send_json(debug_api.debug_events(get_event_bus(), params))
                if sub == "system":
                    return self._send_json(debug_api.debug_system(get_event_bus(), get_agent_registry()))
                if sub == "collab":
                    return self._send_json(debug_api.debug_collab())
                if sub == "selfcheck":
                    return self._send_json(debug_api.debug_selfcheck(get_event_bus(), get_agent_registry()))
                if sub == "usage":
                    # P1 (2026-08-14): usage 四桶统计 — 前缀缓存命中率可观测
                    #   (P0-1/P0-2 收益量化; harness token-meter 移植)
                    from src.deepseek import usage_stats
                    usage_stats.load()
                    return self._send_json(usage_stats.snapshot())
                return self._send_json({"error": f"未知 debug 端点: {sub} (events|system|collab|selfcheck|usage)"}, 400)

            # /api/projects/chain?name=<project> — I-2 (2026-08-05): 继承链解析 (44)
            if path[:3] == ["api", "projects", "chain"]:
                from src.server.project_ingest import ProjectIngest
                from src.paths import PROJECT_ROOT
                ing = ProjectIngest(PROJECT_ROOT)
                name = params.get("name", "")
                if not name:
                    return self._send_json({"error": "name 必填 (查询某项目的继承链)"}, 400)
                return self._send_json(ing.resolve_chain(name))

            self._send_json({"error": "Not found"}, 404)
        except Exception as e:  # E1: 不泄露内部路径 (日志留 detail)
            import logging
            logging.getLogger("api_server").exception("GET 500: %s", e)
            self._send_json({"error": _sanitize_error(e)}, 500)

    def do_POST(self):
        path = self._path_parts()

        try:
            # ── N9 (2026-08-05): v2.0 Interaction Layer API ──
            # /api/v2/messages/abort — F6 打断/停止当前生成
            if path[:4] == ["api", "v2", "messages", "abort"]:
                return self._handle_v2_abort()

            if path[:3] == ["api", "chat", "complete"]:
                return self._handle_chat_complete()
            # /api/v2/messages — 人发消息 (L4 入口)
            if path[:3] == ["api", "v2", "messages"]:
                return self._handle_v2_post_message()
            # /api/v2/events/ack — P-3 (2026-08-06): 丢弃 poison 事件 (前端"丢弃"按钮)。
            #   精确匹配必须在 path[:3] v2/events 发布之前 — 曾无此端点被发布处理器误吞。
            if path == ["api", "v2", "events", "ack"]:
                return self._handle_v2_events_ack()
            # /api/v2/events — 通用 StandardEvent 发布
            if path[:3] == ["api", "v2", "events"]:
                return self._handle_v2_post_event()
            # /api/v2/sessions/<id> — 删除会话 (②b 2026-08-15 去 OpenCode 化: home 对话删除)
            if path[:3] == ["api", "v2", "sessions"] and len(path) == 4:
                return self._handle_v2_sessions_delete(path[3])
            # ②b (2026-08-15 去 OpenCode 化): 终端 PTY 会话 (替代 opencode /api/pty)
            #   POST /api/pty {title?, cwd?} → {id, title}; POST /api/pty/<id>/remove

            #   修 Python REPL 等按尺寸渲染的程序提示符错位)
            if path[:2] == ["api", "pty"] and len(path) == 2:
                from src.server import pty_bridge
                body = self._read_body()
                created = pty_bridge.create_session(
                    title=str(body.get("title") or ""),
                    cwd=str(body.get("cwd") or ""))
                return self._send_json(created, 201)
            if path[:2] == ["api", "pty"] and len(path) == 4 and path[3] == "remove":
                from src.server import pty_bridge
                pty_bridge.remove_session(path[2])
                return self._send_json({"ok": True})
            if path[:2] == ["api", "pty"] and len(path) == 4 and path[3] == "resize":
                from src.server import pty_bridge
                body = self._read_body()
                ok = pty_bridge.resize_session(
                    path[2],
                    rows=int(body.get("rows") or 24),
                    cols=int(body.get("cols") or 80),
                )
                return self._send_json({"ok": ok})

            # /api/memory/save
            if path[:3] == ["api", "memory", "save"]:
                if not self._check_csrf_guard(): return  # P1 (2026-08-06): 第十二轮补 CSRF
                body = self._read_body()
                entry = self.memory.save(
                    project=body.get("project", ""),
                    title=body["title"],
                    content=body["content"],
                    level=body.get("level", 1),
                    tags=body.get("tags", []),
                )
                return self._send_json(entry, 201)


            if path[:3] == ["api", "settings"]:
                if not self._check_csrf_guard(): return  # P1 (2026-08-06): 第十二轮补 CSRF
                body = self._read_body()
                return self._send_json(self.settings.set(body), 200)

            # /api/settings/agent-models/<agent_id> — 逐 agent 模型覆盖设置/清除 (2026-08-10)
            #   body: {provider_id, model_id} 主模型 | {upgrade:true,...} 升级模型
            #         {clear: true} 清主 | {clear:true, upgrade:true} 清升级
            if path[:3] == ["api", "settings", "agent-models"] and len(path) == 4:

                if not self._check_csrf_guard(): return
                from src.server.agent_models import AgentModelStore
                ams = AgentModelStore()
                agent_id = path[3]
                body = self._read_body()
                if body.get("upgrade"):
                    if body.get("clear"):
                        return self._send_json({"ok": ams.clear_upgrade(agent_id)})
                    provider_id = (body.get("provider_id") or "").strip()
                    model_id = (body.get("model_id") or "").strip()
                    if not provider_id or not model_id:
                        return self._send_json({"error": "provider_id 和 model_id 必填"}, 400)
                    ov = ams.set_upgrade(agent_id, provider_id, model_id)
                    return self._send_json({"ok": True, "upgrade": ov}, 201)
                if body.get("clear"):
                    ok = ams.clear_override(agent_id)
                    return self._send_json({"ok": ok})
                provider_id = (body.get("provider_id") or "").strip()
                model_id = (body.get("model_id") or "").strip()
                if not provider_id or not model_id:
                    return self._send_json({"error": "provider_id 和 model_id 必填"}, 400)
                ov = ams.set_override(agent_id, provider_id, model_id)
                return self._send_json({"ok": True, "override": ov}, 201)

            # /api/settings/vision — 识图模型设置 (2026-08-10)
            #   POST {provider_id, model_id} → visual_analyze 用
            if path[:3] == ["api", "settings", "vision"]:

                if not self._check_csrf_guard(): return
                from src.server.agent_models import AgentModelStore
                body = self._read_body()
                provider_id = (body.get("provider_id") or "").strip()
                model_id = (body.get("model_id") or "").strip()
                if not provider_id or not model_id:
                    return self._send_json({"error": "provider_id 和 model_id 必填"}, 400)
                v = AgentModelStore().set_vision(provider_id, model_id)
                return self._send_json({"ok": True, "vision": v}, 201)

            # /api/providers — provider 管理 (参考 cc-switch: 全面预设 + 一键切换)
            #   POST /api/providers            → 创建 {name,type,base_url,api_key,default_model,activate}
            #   POST /api/providers/<id>/activate → 切换激活
            #   POST /api/providers/<id>       → 更新字段
            if path[:2] == ["api", "providers"]:

                #   (注入恶意 base_url/key → 劫持模型调用/外传 prompt)
                if not self._check_csrf_guard(): return
                from src.server.provider_store import ProviderStore
                store = ProviderStore()
                body = self._read_body()
                if len(path) == 2:  # 创建
                    name = (body.get("name") or "").strip()
                    type_key = (body.get("type") or "custom").strip()
                    if not name:
                        return self._send_json({"error": "name 必填"}, 400)
                    prov = store.create(
                        name=name, type_key=type_key,
                        base_url=(body.get("base_url") or "").strip(),
                        api_key=(body.get("api_key") or "").strip(),
                        default_model=(body.get("default_model") or "").strip(),
                        protocol=body.get("protocol"),
                        activate=bool(body.get("activate")),
                    )
                    return self._send_json({"ok": True, "provider": prov}, 201)
                if len(path) == 4 and path[3] == "activate":  # 切换
                    if store.activate(path[2]):
                        return self._send_json({"ok": True, "active_id": path[2]})
                    return self._send_json({"error": f"provider 不存在: {path[2]}"}, 404)
                if len(path) == 4 and path[3] == "fetch-models":  # 拉取模型列表
                    result = store.fetch_models(path[2])
                    if result.get("ok"):
                        return self._send_json({"ok": True, "models": result["models"],
                                                "count": result.get("count", len(result["models"]))})
                    return self._send_json({"error": result.get("error", "拉取失败")}, 422)
                if len(path) == 3:  # 更新
                    fields = {k: body.get(k) for k in
                              ("name", "base_url", "api_key", "default_model", "desc")
                              if body.get(k) is not None}
                    if not fields:
                        return self._send_json({"error": "无可更新字段"}, 400)
                    prov = store.update(path[2], fields)
                    if prov:
                        return self._send_json({"ok": True, "provider": prov})
                    return self._send_json({"error": f"provider 不存在: {path[2]}"}, 404)
                return self._send_json({"error": "未知 provider 操作"}, 400)

            # /api/radar/run — 雷达手动触发 (2026-08-10 补全: 周报/月报从未产出,
            #   只靠周一/每月1号调度; 加手动入口随时跑)
            # body: {type: "weekly"|"monthly"} → 调 RadarMain 流水线 → 返回报告路径+摘要
            if path[:3] == ["api", "radar", "run"]:
                if _authenticate(self.headers) is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (C8)"}, 401)
                body = self._read_body()
                rtype = (body.get("type") or "weekly").strip().lower()
                if rtype not in ("weekly", "monthly"):
                    return self._send_json({"error": "type 需 weekly 或 monthly"}, 400)
                try:
                    from src.research_radar.radar_main import RadarMain, RadarConfig
                    radar = RadarMain(RadarConfig())
                    path = radar.run_weekly() if rtype == "weekly" else radar.run_monthly()
                    content = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
                    return self._send_json({
                        "ok": True, "type": rtype, "path": path,
                        "summary": content[:500], "len": len(content),
                    }, 201)
                except Exception as exc:
                    import logging
                    logging.getLogger("api_server").exception("radar run %s 失败", rtype)
                    return self._send_json({"error": f"radar run 失败: {exc}"}, 500)


            # body: {paper_id, project, note?, topic?, project_path?}

            #   传入后 adopt.py 直接用 — 避免按 name 猜路径写入错误位置
            if path[:3] == ["api", "research-kb", "adopt"]:

                if not self._check_csrf_guard(): return
                body = self._read_body()
                paper_id = (body.get("paper_id") or "").strip()
                project = (body.get("project") or "").strip()
                note = (body.get("note") or "").strip()
                if not paper_id or not project:
                    return self._send_json({"error": "paper_id and project required"}, 400)
                from src.research_radar.adopt import AdoptBridge
                bridge = AdoptBridge()
                result = bridge.adopt(paper_id=paper_id, project=project, note=note,
                                      topic=body.get("topic", ""),
                                      project_path=body.get("project_path", ""))
                if not result.success:
                    return self._send_json({"error": result.error}, 404)
                return self._send_json({
                    "success": True,
                    "paper_id": result.paper_id,
                    "target_project": result.target_project,
                    "fingerprint": result.fingerprint,
                    "destination": result.destination,
                }, 201)

            # /api/projects/ingest — FF6 项目转换: research project add <path> (10_TODO Phase 2.8)
            # body: {path, name?, parent?} → 五步 (校验→profile+L0→KB→registry+daemon→AGENTS.md)

            #   --parent 在函数层有、API 入口断 → 用户无法声明父子继承。
            if path[:3] == ["api", "projects", "ingest"]:

                #   memory)。原加 main/agent token 认证 — 但前端 (Electron 本地) fetch
                #   无 token 管道 → 401 静默吞 → 项目设置"纳入"不起作用 (2026-08-13 用户实测)。
                #   改用 _check_csrf_guard: 允许本地 (oc:///无Origin) + token, 仍挡远端网页。
                if not self._check_csrf_guard():
                    return
                body = self._read_body()
                project_path = (body.get("path") or "").strip()
                if not project_path:
                    return self._send_json({"error": "path 必填"}, 400)
                if not Path(project_path).is_dir():
                    return self._send_json({"error": f"path 不是目录: {project_path}"}, 422)
                from src.server.project_ingest import ProjectIngest
                ing = ProjectIngest(PROJECT_ROOT)

                parent_raw = body.get("parent")
                result = ing.add(project_path,
                                 name=(body.get("name") or "").strip() or None,
                                 parent=parent_raw)
                if not result.get("ok"):
                    return self._send_json({"error": result.get("error", "ingest 失败")}, 422)
                return self._send_json(result, 201)


            # body: {name, parents: [父1, 父2, ...]} — 空数组=清空继承
            if path[:3] == ["api", "projects", "update"]:
                if not self._check_csrf_guard(): return
                body = self._read_body()
                name = str(body.get("name") or "").strip()
                if not name:
                    return self._send_json({"error": "name 必填"}, 400)
                from src.server.project_ingest import ProjectIngest
                ing = ProjectIngest(PROJECT_ROOT)
                result = ing.set_parent(name, body.get("parents"))
                if not result.get("ok"):
                    return self._send_json({"error": result.get("error", "更新失败")}, 422)
                return self._send_json(result, 200)

            # /api/poison/list — P-3 (2026-08-06): 列出未处理的 poison 事件供 Request 面板显示
            if path[:3] == ["api", "poison", "list"]:
                bus = get_event_bus()
                # 查最近 50 条 system_event，前端过滤 POISON_EVENT_DETECTED
                raw = bus.list_events(after_seq=0, limit=200)
                poison_events = []
                for evt in raw:
                    # to_bus_event 将 payload.event_type pop 到 evt.type
                    if getattr(evt, "type", "") != "POISON_EVENT_DETECTED":
                        continue
                    # P-3 (2026-08-06): 只列 pending — 已丢弃 (done) 不再显示
                    #   (list_events 不过滤 status, 曾丢弃后仍返回)。
                    if getattr(evt, "status", "") != "pending":
                        continue
                    pl = getattr(evt, "payload", None) or {}
                    if isinstance(pl, str):
                        try: pl = json.loads(pl)
                        except Exception: continue
                    poison_events.append({
                        "id": getattr(evt, "id", ""),
                        "seq": getattr(evt, "seq", 0),
                        "source": getattr(evt, "source", ""),
                        "ts": getattr(evt, "ts", ""),
                        "raw_event_id": pl.get("raw_event_id", ""),
                        "raw_type": pl.get("raw_type", ""),
                        "error": pl.get("error", ""),
                        "from_agent": pl.get("from_agent", ""),
                    })
                return self._send_json({"events": poison_events})


            # body: {pattern_id, target_project, target_domain?, problem_description?}
            if path[:3] == ["api", "transfer", "borrow"]:
                if not self._check_csrf_guard(): return  # P1 (2026-08-06): 第十二轮补 CSRF
                body = self._read_body()
                pattern_id = (body.get("pattern_id") or "").strip()
                target_project = (body.get("target_project") or "").strip()
                if not pattern_id or not target_project:
                    return self._send_json({"error": "pattern_id and target_project required"}, 400)
                store, loop = get_transfer_components()
                pattern = store.get(pattern_id)
                if pattern is None:
                    return self._send_json({"error": f"pattern not found: {pattern_id}"}, 404)
                target_domain = (body.get("target_domain") or "").strip()
                problem_desc = (body.get("problem_description") or pattern.description).strip()
                hyps = loop.borrow(
                    problem_description=problem_desc,
                    target_project=target_project,
                    target_domain=target_domain,
                    max_candidates=1,
                )
                if not hyps:
                    return self._send_json({"error": "no hypothesis generated"}, 422)
                return self._send_json({"hypothesis": hyps[0].to_dict()}, 201)


            if len(path) >= 5 and path[:3] == ["api", "transfer", "hypotheses"] and path[-1] == "approve":

                if not self._check_csrf_guard(): return
                h_id = path[3]
                _, loop = get_transfer_components()
                h = loop.approve(h_id)
                if h is None:
                    return self._send_json({"error": f"hypothesis not found: {h_id}"}, 404)
                return self._send_json({"hypothesis": h.to_dict()})


            # body: {outcome, metrics?, baseline_metrics?, why?}
            if len(path) >= 5 and path[:3] == ["api", "transfer", "hypotheses"] and path[-1] == "validate":

                if not self._check_csrf_guard(): return
                h_id = path[3]
                body = self._read_body()
                outcome = (body.get("outcome") or "").strip()
                if outcome not in ("confirmed", "refuted", "conditional"):
                    return self._send_json({"error": "outcome must be confirmed|refuted|conditional"}, 400)
                _, loop = get_transfer_components()
                evidence = loop.validate(
                    hypothesis_id=h_id,
                    outcome=outcome,
                    metrics=body.get("metrics") or {},
                    baseline_metrics=body.get("baseline_metrics") or {},
                    why_succeeded=body.get("why_succeeded", ""),
                    why_failed=body.get("why_failed", ""),
                    boundary_conditions=body.get("boundary_conditions", ""),
                )
                if evidence is None:
                    return self._send_json({"error": f"hypothesis not found: {h_id}"}, 404)
                return self._send_json({"evidence": evidence.to_dict()}, 201)

            # /api/task/create — 38 C1: 曾 404 (任务只能走 /api/agent/<id>/task 发事件)
            if path[:3] == ["api", "task", "create"]:
                if not self._check_csrf_guard():
                    return
                body = self._read_body()
                result = self.task.create(
                    title=body.get("title", ""),
                    description=body.get("description", ""),
                    project=body.get("project", ""),
                    priority=body.get("priority", "P2"),
                )
                if not result.get("ok") or not result.get("id"):
                    return self._send_json(result, 400)
                return self._send_json(result, 201)

            # /api/task/<id>/cancel
            if len(path) >= 4 and path[:2] == ["api", "task"] and path[-1] == "cancel":
                if not self._check_csrf_guard(): return
                task_id = path[2]
                return self._send_json(self.task.cancel(task_id))

            # /api/task/<id>/retry
            if len(path) >= 4 and path[:2] == ["api", "task"] and path[-1] == "retry":
                if not self._check_csrf_guard(): return
                task_id = path[2]
                return self._send_json(self.task.retry(task_id))

            # /api/experiment/<id>/start — 生命周期 (38 B4: 曾方法在但未暴露 API)
            if len(path) >= 4 and path[:2] == ["api", "experiment"] and path[-1] == "start":
                if not self._check_csrf_guard(): return
                exp_id = path[2]
                result = self.experiment.start(exp_id)
                if result is None:
                    return self._send_json({"error": f"Experiment {exp_id} not found or not queued"}, 404)
                return self._send_json(result)

            # /api/experiment/<id>/update_metrics — 生命周期 (38 B4)
            if len(path) >= 4 and path[:2] == ["api", "experiment"] and path[-1] == "update_metrics":
                if not self._check_csrf_guard(): return
                exp_id = path[2]
                body = self._read_body()
                metrics = body.get("metrics") if isinstance(body.get("metrics"), dict) else {}
                result = self.experiment.update_metrics(exp_id, metrics)
                if result is None:
                    return self._send_json({"error": f"Experiment {exp_id} not found"}, 404)
                return self._send_json(result)

            # /api/experiment/<id>/complete — 生命周期 (38 B4)
            if len(path) >= 4 and path[:2] == ["api", "experiment"] and path[-1] == "complete":
                if not self._check_csrf_guard(): return
                exp_id = path[2]
                body = self._read_body()
                success = _as_bool(body.get("success", True))  # M6: "false" → False
                result = self.experiment.complete(exp_id, success=success)
                if result is None:
                    return self._send_json({"error": f"Experiment {exp_id} not found or not running"}, 404)
                return self._send_json(result)

            # /api/experiment/<id>/stop
            if len(path) >= 4 and path[:2] == ["api", "experiment"] and path[-1] == "stop":
                if not self._check_csrf_guard(): return
                exp_id = path[2]
                return self._send_json(self.experiment.stop(exp_id))

            # /api/experiment/create
            if path[:3] == ["api", "experiment", "create"]:
                if not self._check_csrf_guard(): return
                body = self._read_body()
                entry = self.experiment.create(
                    name=body.get("name", "untitled"),
                    project=body.get("project", ""),
                    config=body.get("config"),
                    tags=body.get("tags", []),
                    fingerprint=body.get("fingerprint"),
                    dataset_version=body.get("dataset_version"),
                )
                return self._send_json(entry, 201)

            # /api/collab/start — 发起协作任务 (39 MA1 接收→分解→确认判断)
            # body: {goal, project?, budget_estimate?, origin?}
            if path[:3] == ["api", "collab", "start"]:
                if not self._check_csrf_guard():
                    return
                body = self._read_body()
                goal = str(body.get("goal", "")).strip()
                if not goal:
                    return self._send_json({"error": "goal 必填"}, 400)
                try:
                    budget = int(body.get("budget_estimate") or 0)
                except (TypeError, ValueError):
                    budget = 0
                collab_id = get_collaborator().start_collab(
                    goal=goal,
                    project=str(body.get("project", "")),
                    budget_estimate=budget,
                    origin=str(body.get("origin", "user")),
                )
                return self._send_json({"ok": True, "collab_id": collab_id}, 201)

            # /api/collab/<id>/confirm — 大任务人确认 (39 MA3: 逐项 approved/modified/rejected)
            # body: {decisions: [{task_id, decision: approved|modified|rejected, desc?, cost_tier?}], plan?}
            if len(path) >= 4 and path[:2] == ["api", "collab"] and path[-1] == "confirm":
                if not self._check_csrf_guard():
                    return
                body = self._read_body()
                try:
                    updated = get_collaborator().confirm(
                        path[2],
                        decisions=body.get("decisions"),
                        plan=body.get("plan"),
                        confirmed_by=body.get("confirmed_by", "human"),
                    )
                    return self._send_json({"ok": True, "collab": updated})
                except KeyError as exc:
                    return self._send_json({"error": str(exc)}, 404)


            # body: {template, name?, manager_id?} → registry.spawn_worker + READY

            #    不靠 prompt 自觉 — worker 不能 spawn, 管理层只能 spawn ⊆自己的。

            if path[:3] == ["api", "agent", "spawn"]:
                # S8 (2026-08-05): per-agent 身份 — caller 必须是 manager (或 main),
                #   曾单 token + body manager_id 可任意冒充 → worker 能伪装 main 去 spawn
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (S8)"}, 401)
                body = self._read_body()
                template = str(body.get("template", "")).strip()
                if not template:
                    return self._send_json({"error": "template 必填"}, 400)
                registry = get_agent_registry()
                if template not in registry.templates:
                    return self._send_json(
                        {"error": f"未知模板 {template} (可用: {sorted(registry.templates)})"}, 404)
                name = str(body.get("name") or template)
                manager_id = str(body.get("manager_id") or "main")
                if caller != manager_id and caller != "main":
                    return self._send_json(
                        {"error": f"权限拒绝: {caller} 只能以自己或 main 身份 spawn (S8 会话身份)"}, 403)

                manager = registry.get(manager_id)
                manager_role = manager.template_id if manager is not None else "main"
                from src.agent.permissions import PermissionMatrix
                pm = PermissionMatrix()
                if not pm.can_spawn(manager_role, template):

                    if template in ("planner", "memory_manager", "research") \
                            and manager_role in ("planner", "memory_manager", "research"):
                        bus = get_event_bus()
                        from src.events.types import make_event  # 延迟 import
                        evt = bus.publish(make_event(
                            "TASK_ESCALATED", source=manager_id, priority=5,
                            payload={
                                "task_id": f"{manager_id}-{datetime.now().strftime('%H%M%S')}",
                                "from_agent": manager_id, "template": template,
                                "reason": f"同级 spawn 审批: {manager_role} 请求 spawn {template} (39 .5)",
                                "title": f"审批: {manager_role} → {template}",
                            }))
                        return self._send_json(
                            {"ok": True, "pending_approval": True, "event_id": evt.id,
                             "message": f"已向 main 发起同级 spawn 审批 ({manager_role}→{template})"}, 202)
                    return self._send_json(
                        {"error": f"权限拒绝: {manager_role} 无权 spawn {template} (39  委托子集)"}, 403)
                worker = registry.spawn_worker(template, name, manager_id=manager_id)
                try:
                    from src.agent.models import AgentStatus
                    registry.transition(worker.id, AgentStatus.READY)
                except ValueError:
                    pass
                return self._send_json({
                    "ok": True, "agent_id": worker.id, "template_id": worker.template_id,
                    "name": worker.name, "manager_id": worker.manager_id}, 201)


            # body: {task_id?, result_summary, success?} → TASK_PHASE_COMPLETE

            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "report":
                # S8 (2026-08-05): per-agent 身份 — 只能以自己身份汇报 (曾单 token 可冒充任意 agent)
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (S8)"}, 401)
                agent_id = path[2]
                # S8: 普通 agent 只能以自己身份汇报; main (超级身份/旧系统 token) 可代表任意 (bootstrap)
                if caller != agent_id and caller != "main":
                    return self._send_json(
                        {"error": f"权限拒绝: {caller} 不能以 {agent_id} 身份汇报 (S8 会话身份)"}, 403)
                body = self._read_body()
                bus = get_event_bus()
                from src.events.types import make_event  # 延迟 import

                try:
                    _ag = get_agent_registry().get(agent_id)
                    manager_id = _ag.manager_id if _ag is not None else "main"
                except Exception:
                    manager_id = "main"
                task_id = str(body.get("task_id") or f"{agent_id}-{datetime.now().strftime('%H%M%S')}")
                summary = str(body.get("result_summary") or body.get("summary") or "").strip() \
                    or "任务完成"
                success = body.get("success", True) not in (False, "false", 0, "0")
                evt = bus.publish(make_event(
                    "TASK_PHASE_COMPLETE",
                    source=agent_id,
                    target=manager_id,  # CM-1: 定向直接 manager (广播改定向, 不越级)
                    priority=2,
                    payload={
                        "task_id": task_id,
                        "agent": agent_id,
                        "phase": "done",
                        "summary": summary,
                        "success": success,
                        "result_summary": summary,
                        "artifacts": body.get("artifacts") or [],
                        "collab_id": body.get("collab_id", ""),
                        "accept_progress": body.get("accept_progress"),
                    },
                ))
                # CM-2 (2026-08-05): 汇报落盘 manager 收件箱 (state/reports/<manager_id>.jsonl)
                try:
                    from src.agent.inbox import append_report
                    append_report(manager_id, {
                        "kind": "report", "from": agent_id, "task_id": task_id,
                        "summary": summary[:500], "success": success,
                        "ts": datetime.now().isoformat(timespec="seconds"),
                    })
                except Exception:
                    pass
                return self._send_json({"ok": True, "task_id": task_id, "event_id": evt.id}, 201)




            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "escalate":
                # S8: per-agent 身份 — 只能以上交自己的身份
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (S8)"}, 401)
                agent_id = path[2]
                # S8: 普通 agent 只能以上交自己的身份; main (超级身份) 可代表任意
                if caller != agent_id and caller != "main":
                    return self._send_json(
                        {"error": f"权限拒绝: {caller} 不能以 {agent_id} 身份上交 (S8 会话身份)"}, 403)
                body = self._read_body()
                bus = get_event_bus()
                from src.events.types import make_event  # 延迟 import
                # CM-1/CM-4 (2026-08-05): 上交定向到直接 manager (不越级)
                try:
                    _ag = get_agent_registry().get(agent_id)
                    manager_id = _ag.manager_id if _ag is not None else "main"
                except Exception:
                    manager_id = "main"
                task_id = str(body.get("task_id") or f"{agent_id}-{datetime.now().strftime('%H%M%S')}")
                requirement = str(body.get("requirement") or "").strip() or "请求上级协助"
                evt = bus.publish(make_event(
                    "AGENT_FAILED",
                    source=agent_id,
                    target=manager_id,  # CM-1: 定向直接 manager (不越级)
                    priority=5,
                    payload={
                        "task_id": task_id,
                        "agent": agent_id,
                        "failure_summary": f"[上报] {requirement}",
                        "reflection": "request_manager: 超权限/需要协助，上交上级决策",
                        "confidence": 0.0,
                        "attempts": 1,
                        "collab_id": body.get("collab_id", ""),
                    },
                ))
                # CM-2 (2026-08-05): 上交落盘 manager 收件箱
                try:
                    from src.agent.inbox import append_report
                    append_report(manager_id, {
                        "kind": "escalate", "from": agent_id, "task_id": task_id,
                        "requirement": requirement[:500],
                        "ts": datetime.now().isoformat(timespec="seconds"),
                    })
                except Exception:
                    pass
                return self._send_json({"ok": True, "task_id": task_id, "event_id": evt.id}, 201)

            # /api/agent/<id>/terminate — 终止子 agent (K, 2026-08-05)
            # body: {task_id?, collab_id?} → TERMINATED + 未完成任务标 failed (依赖断裂)
            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "terminate":

                #   使无 token 外部 HTTP 可 terminate 任意 agent, 绕过 S8/K-1 层级。
                #   前端右键终止经桌面 IPC get-agent-token 取 main token 再带 X-Agent-Token。
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (K/FIX-1)"}, 401)
                target_id = path[2]
                body = self._read_body()
                registry = get_agent_registry()

                #   更新状态 (如 RUNNING) 后缓存未刷新 → 权限/状态判断基于陈旧快照
                #   (sleep 409 "仅 RUNNING 可转 WAITING" 误报; terminate 同理)。与
                #   /api/agent/list 对齐: 先 reload (实测 0.37ms/次, 10_TODO P1-5)。
                registry.reload()
                agent = registry.get(target_id)
                if agent is None:
                    return self._send_json({"error": f"agent not found: {target_id}"}, 404)
                # K-1 权限: main 全部 / 管理层只能杀自己 spawn 的 worker / worker 不能杀别人
                if caller != "main" and agent.manager_id != caller:
                    return self._send_json(
                        {"error": f"权限拒绝: {caller} 只能终止自己 spawn 的 agent (K-1 按层级)"}, 403)
                try:
                    from src.agent.models import AgentStatus
                    registry.transition(target_id, AgentStatus.TERMINATED)
                except ValueError:
                    pass  # 已终止等
                # K-2 (真杀): api_server 是独立进程取不到 daemon 的 executor —
                #   daemon 侧周期性 cancel_terminated(registry) 取消 TERMINATED agent 的执行
                #   (executor._run 执行前也检查 TERMINATED 直接跳过)。
                # K-3: 协作影响 — 未完成任务标 failed (reason=killed) → 依赖断裂

                #   不靠 body (曾不传则协作不感知 worker 被杀)。
                try:
                    _cp = registry.load_checkpoint(target_id) or {}
                    _ts = _cp.get("task_state") or {}
                    task_id = str(_ts.get("task_id") or body.get("task_id") or f"{target_id}-killed")
                    k_collab_id = str(_ts.get("collab_id") or body.get("collab_id") or "")
                except Exception:
                    task_id = str(body.get("task_id") or f"{target_id}-killed")
                    k_collab_id = str(body.get("collab_id") or "")
                try:
                    bus = get_event_bus()
                    from src.events.types import make_event
                    bus.publish(make_event(
                        "TASK_PHASE_COMPLETE", source=target_id, target="main",
                        priority=2,
                        payload={"task_id": task_id, "agent": target_id, "phase": "done",
                                 "summary": "agent 被终止 (killed)", "success": False,
                                 "reason": "killed", "collab_id": k_collab_id}))
                except Exception:
                    pass
                return self._send_json({"ok": True, "agent_id": target_id, "status": "terminated"}, 200)

            # /api/agent/<id>/sleep — agent 睡眠 (SL, 2026-08-05): waiting + AGENT_SLEEP → 到点 WAKE
            # body: {duration_s, reason, check_cmd}
            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "sleep":

                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (SL/FIX-4)"}, 401)
                target_id = path[2]
                body = self._read_body()
                try:
                    duration_s = int(body.get("duration_s") or 60)
                except (TypeError, ValueError):
                    return self._send_json({"error": "duration_s 需为数字"}, 400)
                if not (1 <= duration_s <= 86400):
                    return self._send_json({"error": "duration_s 需在 1-86400"}, 400)
                reason = str(body.get("reason") or "等待外部条件").strip() or "等待外部条件"
                check_cmd = str(body.get("check_cmd") or "").strip()
                wait_event = str(body.get("wait_event") or "").strip()  # S7-2: API 端点补 wait_event 透传
                registry = get_agent_registry()

                #   否则 daemon 跨进程置 RUNNING 后 sleep 误报 409 (仅 RUNNING 可转 WAITING)。
                registry.reload()
                agent = registry.get(target_id)
                if agent is None:
                    return self._send_json({"error": f"agent not found: {target_id}"}, 404)
                # SL-2 权限: 本人 / main / 管理层代发自己 spawn 的 worker (同 kill K-1)
                if caller != "main" and caller != target_id:
                    if agent.manager_id != caller:
                        return self._send_json(
                            {"error": f"权限拒绝: {caller} 不能代发 {target_id} 睡眠 (SL)"}, 403)

                #   Python 把 `datetime` 当作整个 do_POST 的局部变量 → 其他分支 (task handler)
                #   的 `datetime.now()` 因未过 sleep 分支 → UnboundLocalError → 500。
                #   模块级已有 `from datetime import datetime`, 这里只补 `timedelta`。
                from datetime import timedelta
                wake_at = (datetime.now() + timedelta(seconds=duration_s)).isoformat(timespec="seconds")
                # S7-1 (2026-08-06 审查修): transition 失败 → 返回 409 带原因
                #   曾 catch ValueError 静默 pass → 状态不变但事件已发 + timer 已设 → 不一致。
                try:
                    from src.agent.models import AgentStatus
                    registry.transition(target_id, AgentStatus.WAITING, wake_at=wake_at)
                except ValueError as e:
                    return self._send_json(
                        {"error": f"无法休眠: {e} (仅 RUNNING 状态可转 WAITING)", "agent_id": target_id}, 409)
                bus = get_event_bus()
                from src.events.types import make_event
                sleep_payload = {"agent": target_id, "reason": reason,
                                 "check_cmd": check_cmd, "duration_s": duration_s}
                if wait_event:  # S7-2: API 端点透传 wait_event
                    sleep_payload["wait_event"] = wait_event
                evt = bus.publish(make_event(
                    "AGENT_SLEEP", source=target_id, priority=2, wake_at=wake_at,
                    payload=sleep_payload))
                try:
                    registry.set_timer(target_id, wake_at, evt.id)
                except Exception as e:
                    # S6-3 (2026-08-06 P3): 曾静默 pass — timer 设置失败时
                    #   agent 到点不会 WAKE → 永久卡 waiting。现打 warning。
                    import logging
                    logging.warning("agent_sleep set_timer 失败: %s %s", target_id, e)
                return self._send_json({"ok": True, "agent_id": target_id,
                                        "sleep_event_id": evt.id, "wake_at": wake_at}, 201)

            # /api/agent/<id>/task — 给指定 Agent 派任务 (分层 agent 通电: 前端任务入口 + delegate_task 协作工具)
            # body: {project, title, description?, worker_type?, accept?, collab_id?}
            # → 发 TASK_CREATED 到事件总线 → daemon 的 Scheduler 消费 → spawn worker (runtime.py _handle_task_created)

            if len(path) >= 4 and path[:2] == ["api", "agent"] and path[-1] == "task":
                # S8 (2026-08-05): 带 per-agent token → 调用者必须就是 delegator (防冒充派发);
                #   无 token (浏览器/人 前端派任务) → 视为 main 允许 (UI 面不锁, 42 R2 原则)
                caller = _authenticate(self.headers)
                agent_id = path[2]
                body = self._read_body()
                registry = get_agent_registry()
                agent = registry.get(agent_id)
                if agent is None:
                    return self._send_json({"error": f"agent not found: {agent_id}"}, 404)

                #     caller(manager_id) 缺省视为 main。硬编码, 不靠 prompt。
                delegator = str(body.get("manager_id") or "main")
                if caller is not None and caller != delegator and caller != "main":
                    return self._send_json(
                        {"error": f"权限拒绝: {caller} 不能以 {delegator} 身份派发 (S8 会话身份)"}, 403)
                if delegator != "main" and delegator != agent.manager_id:
                    return self._send_json(
                        {"error": f"权限拒绝: {delegator} 不是 {agent_id} 的 manager, 不能派发 (39  不越级)"}, 403)
                # worker_type: 显式指定, 否则按 agent capabilities 推断 → 默认 coding
                worker_type = body.get("worker_type") or _infer_worker_type(agent.capabilities)
                bus = get_event_bus()
                from src.events.types import make_event  # 延迟 import

                task_id = body.get("task_id") or f"{agent_id}-{datetime.now().strftime('%H%M%S')}"
                evt = bus.publish(make_event(
                    "TASK_CREATED",
                    source=agent_id,

                    priority=3,
                    payload={
                        "task_id": task_id,
                        "agent_id": agent_id,
                        "worker_type": worker_type,
                        "title": body.get("title", ""),
                        "description": body.get("description", ""),
                        "project": body.get("project", ""),
                        "assignee_template": _template_for_worker_type(worker_type),
                        "accept": body.get("accept") or [],
                        "collab_id": body.get("collab_id", ""),

                        #     delegate 带 cost_tier=high → CostRouter 路由到 Pro (实例锁定)
                        "cost_tier": body.get("cost_tier") or "",
                    },
                ))
                return self._send_json({"ok": True, "task_id": task_id, "event_id": evt.id,
                                        "worker_type": worker_type}, 201)

            # /api/tools/audit — T6: 工具执行审计查询
            if path == ["api", "tools", "audit"]:
                if not self._is_local_request():
                    return self._send_json({"error": "forbidden"}, 403)
                try:
                    limit = min(int(params.get("limit", 50)), 200)
                except ValueError:
                    limit = 50
                agent_filter = params.get("agent", "").strip()
                tool_filter = params.get("tool", "").strip()
                audit_file = PROJECT_ROOT / "state" / "tool_audit.jsonl"
                results: list[dict] = []
                if audit_file.exists():
                    try:
                        lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
                    except OSError:
                        lines = []
                    for line in lines[-limit * 2:]:  # 多读一些以应对过滤
                        try:
                            entry = json.loads(line)
                        except (json.JSONDecodeError, OSError):
                            continue
                        if agent_filter and agent_filter not in str(entry.get("args", {})):
                            continue
                        if tool_filter and entry.get("tool") != tool_filter:
                            continue
                        results.append(entry)
                    results = results[-limit:]
                return self._send_json({"results": results, "count": len(results)})

            # /api/tools/execute — ToolRegistry 生产入口 (38 A1: 修"零调用")
            # body: {tool: "paper", args: {...}, caller_agent?}


            if path[:3] == ["api", "tools", "execute"]:
                from src.tools.base import ToolRegistry  # 延迟 import
                from src.agent.permissions import PermissionMatrix
                body = self._read_body()
                # S8 (2026-08-05): 身份来自 token (per-agent), 不信 body 自称 caller_agent —
                #   曾单 token + caller_agent 可伪装 main 绕过硬约束
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (S8)"}, 401)
                tool_name = body.get("tool", "")
                if tool_name not in ToolRegistry.list_tools():
                    return self._send_json({"error": f"未知工具: {tool_name} (可用: {sorted(ToolRegistry.list_tools())})"}, 404)
                caller_agent = str(body.get("caller_agent") or caller)
                # S8: 普通 agent 只能以自己身份调工具; main (超级身份/旧系统 token) 可代表任意
                if caller != "main" and caller_agent != caller:
                    return self._send_json(
                        {"error": f"权限拒绝: 身份 {caller} 与声称的 {caller_agent} 不符 (S8 会话身份)"}, 403)
                registry = get_agent_registry()
                agent = registry.get(caller_agent)
                if agent is None:
                    return self._send_json({"error": f"调用者 agent 不存在: {caller_agent}"}, 403)
                caller_role = agent.template_id
                if not PermissionMatrix().can_direct_use(caller_role, tool_name):
                    return self._send_json(
                        {"error": f"权限拒绝: {caller_role}({caller_agent}) 不能直接使用工具 {tool_name} "
                                  f"(39  持有/使用分离, 仅可委托)"}, 403)

                #   项目可读根内。曾直调 ToolRegistry.execute 无沙箱 → 任意文件读
                #   (RCE 链: 泄露 token → 冒充 agent → file_read .env / python shell)。
                args = body.get("args") or {}
                sandbox_err = _validate_tool_path(tool_name, args, agent)
                if sandbox_err:
                    return self._send_json({"error": sandbox_err}, 403)
                args_final = args if isinstance(args, dict) else {}
                args_final["_caller"] = caller_agent
                result = ToolRegistry.execute(tool_name, **args_final)
                return self._send_json({
                    "tool": tool_name,
                    "success": result.success,
                    "output": result.output,
                    "error": result.error,
                    "metadata": result.metadata,
                }, 200 if result.success else 400)

            # /api/permissions/grant — T7: 动态权限提升 (main 或管理层临时授权)
            # body: {agent_id, tools[], ttl_s}
            if path == ["api", "permissions", "grant"]:
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权"}, 401)
                body = self._read_body()
                agent_id = str(body.get("agent_id") or "")
                tools = body.get("tools") or []
                # T7-3 (2026-08-06 P3): ttl_s 非数字 → 500 → try/except 默认 300
                try:
                    ttl_s = int(body.get("ttl_s") or 300)
                except (TypeError, ValueError):
                    ttl_s = 300
                from src.agent.permissions import PermissionMatrix
                pm = PermissionMatrix()
                # 权限校验: 只有 main 或该 agent 的管理层可 grant
                registry = get_agent_registry()
                agent = registry.get(agent_id)
                if agent is None:
                    return self._send_json({"error": f"agent 不存在: {agent_id}"}, 404)
                if caller != "main" and agent.manager_id != caller:
                    return self._send_json({"error": f"权限拒绝: {caller} 不能为 {agent_id} 授权"}, 403)
                result = pm.grant_temporary(agent_id, list(tools), ttl_s)
                if result.get("granted"):
                    return self._send_json(result, 201)
                return self._send_json(result, 400)

            # /api/permissions/temporary — T7: 列出当前临时授权
            if path == ["api", "permissions", "temporary"]:
                if not self._is_local_request():
                    return self._send_json({"error": "forbidden"}, 403)
                from src.agent.permissions import PermissionMatrix
                return self._send_json({"grants": PermissionMatrix().list_temporary()})

            # /api/permissions/revoke — T7: 撤销临时授权
            # body: {agent_id}
            if path == ["api", "permissions", "revoke"]:
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权"}, 401)
                body = self._read_body()
                agent_id = str(body.get("agent_id") or "")
                from src.agent.permissions import PermissionMatrix
                result = PermissionMatrix().revoke_temporary(agent_id)
                return self._send_json(result)

            self._send_json({"error": "Not found"}, 404)
        except Exception as e:  # E1: 不泄露内部路径 (日志留 detail)
            import logging
            logging.getLogger("api_server").exception("POST 500: %s", e)
            self._send_json({"error": _sanitize_error(e)}, 500)

    def do_DELETE(self):
        path = self._path_parts()
        params = self._query_params()

        try:
            # /api/providers/<id> — 删除 provider (2026-08-10, provider 管理)
            if len(path) == 3 and path[:2] == ["api", "providers"]:
                from src.server.provider_store import ProviderStore
                if ProviderStore().delete(path[2]):
                    return self._send_json({"ok": True})
                return self._send_json({"error": f"provider 不存在: {path[2]}"}, 404)

            # /api/memory/<id>
            if len(path) >= 3 and path[:2] == ["api", "memory"]:
                entry_id = path[2]
                ok = self.memory.delete(entry_id, params.get("project", ""))
                return self._send_json({"ok": ok})

            # /api/agent/<id> — 物理删除已终止 agent (B5, 2026-08-06)
            #   与 terminate (标记 TERMINATED, 保留记录) 不同: DELETE 真正移除
            #   cache+DB+token+checkpoint。仅允许删 TERMINATED, 活跃 agent 先 terminate。
            if len(path) == 3 and path[:2] == ["api", "agent"]:
                caller = _authenticate(self.headers)
                if caller is None:
                    return self._send_json({"error": "未授权: 需有效 X-Agent-Token (B5/DELETE)"}, 401)
                target_id = path[2]
                registry = get_agent_registry()
                agent = registry.get(target_id)
                if agent is None:
                    return self._send_json({"error": f"agent not found: {target_id}"}, 404)
                if caller != "main" and agent.manager_id != caller:
                    return self._send_json(
                        {"error": f"权限拒绝: {caller} 只能删除自己 spawn 的 agent (K-1 按层级)"}, 403)
                try:
                    registry.delete_agent(target_id)
                except ValueError as e:  # 未终止 → 提示先 terminate
                    return self._send_json({"error": str(e)}, 409)
                return self._send_json({"ok": True, "agent_id": target_id, "deleted": True})

            self._send_json({"error": "Not found"}, 404)
        except Exception as e:  # E1: 不泄露内部路径 (日志留 detail)
            import logging
            logging.getLogger("api_server").exception("DELETE 500: %s", e)
            self._send_json({"error": _sanitize_error(e)}, 500)

    def do_OPTIONS(self):
        """CORS preflight — C2: 只授权本地 origin; H1: 允许 X-Agent-Token header。"""
        origin = self._local_origin()
        if origin is None:
            self.send_response(403)  # 远端 origin → 拒绝
            self.end_headers()
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        # H1 (2026-08-06): 曾缺 X-Agent-Token → 浏览器 token 端点 preflight 失败
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, X-Agent-Token, X-Agent-Id")
        self.end_headers()


# ═══════════════════════════════════════════════════════
# Server
# ═══════════════════════════════════════════════════════

def run_server(host: str = "127.0.0.1", port: int = 8765):

    #   路径 "state", 从非项目根 cwd 启动时写错位置/测试进程覆盖生产统计。
    try:
        from src.deepseek import usage_stats
        from src.paths import PROJECT_ROOT
        usage_stats.set_state_dir(PROJECT_ROOT / "state")
        usage_stats.load()
    except Exception:
        pass
    # ②b (2026-08-15 去 OpenCode 化): 终端 PTY 桥 (WebSocket, 8766) — 独立线程
    try:
        from src.server import pty_bridge
        pty_bridge.start_bridge_thread()
    except Exception:
        pass

    server = ThreadingHTTPServer((host, port), APIHandler)
    print(f"🔬 Research Agent API Server")
    print(f"   http://{host}:{port}")
    print(f"   Endpoints: /api/memory/* | /api/task/* | /api/experiment/* | /api/agent/* "
          f"| /api/v2/* (N9 Interaction Layer) | /health")
    print(f"   Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Research Agent API Server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    run_server(args.host, args.port)
