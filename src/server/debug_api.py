"""
Debug 接口 — 系统诊断 (2026-08-10, 用户拍板"debug接口全面实现, 而不是写脚本调试")

替代 scripts/ 下一次性调试脚本 (check_bus.py / event_flow_probe.py / collab_monitor.py / verify_*) —
把调试能力产品化为 GET /api/debug/* 只读诊断端点:

  1. /api/debug/events    — 事件流查看 (替代 check_bus 直连 SQLite): 按 status/type/source 过滤
  2. /api/debug/system    — 系统状态: daemon 存活 + agent 统计 + bus 状态/游标 + memory 水位 + pipeline
  3. /api/debug/collab    — 协作/异常: collab_state 目录 + poison 事件 + bus 失败审计
  4. /api/debug/selfcheck — 全链路自检: daemon/agent/bus/memory 健康断言一键跑 (秒级, 不触发 LLM)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT


def _state_dir() -> Path:
    return PROJECT_ROOT / "state"


# ═══════════════════════════════════════════════════════════
# 1. 事件流查看
# ═══════════════════════════════════════════════════════════

def debug_events(bus: Any, params: dict) -> dict:
    """事件流查看 — 替代 check_bus.py 直连 SQLite。

    query: status=(pending|done|failed|*) / type= / source= / limit=<1-500> / project=
    返回: count + by_status + 事件列表 (seq/type/source/target/status/ts/payload 摘要)
    """
    try:
        limit = int(params.get("limit", 100))
    except ValueError:
        limit = 100
    limit = max(1, min(limit, 500))
    status_f = (params.get("status") or "").strip()
    type_f = (params.get("type") or "").strip()
    source_f = (params.get("source") or "").strip()
    project_f = params.get("project")

    evts = bus.list_events(after_seq=0, limit=limit * 4, order="desc",
                           include_deltas=False, project=project_f if project_f else None)
    items = []
    for e in evts:
        st = getattr(e, "status", "")
        t = str(getattr(e, "type", ""))
        src = str(getattr(e, "source", ""))
        if status_f and st != status_f:
            continue
        if type_f and type_f not in t:
            continue
        if source_f and src != source_f:
            continue
        pl = e.payload if isinstance(e.payload, dict) else {}
        items.append({
            "seq": getattr(e, "seq", 0),
            "id": getattr(e, "id", ""),
            "type": t,
            "source": src,
            "target": getattr(e, "target", ""),
            "status": st,
            "ts": getattr(e, "ts", ""),
            "project": getattr(e, "project", ""),
            "payload": {k: pl[k] for k in list(pl)[:8]},  # 摘要前 8 字段
        })
        if len(items) >= limit:
            break
    stats = bus.stats()
    return {"count": len(items), "limit": limit,
            "by_status": stats.get("by_status", {}), "events": items}


# ═══════════════════════════════════════════════════════════
# 2. 系统状态诊断
# ═══════════════════════════════════════════════════════════

def _daemon_status() -> dict:
    """daemon 存活 — 读 state/daemon.pid + 进程存活检查 (R11 同款逻辑, 不依赖 api_server)。"""
    import os
    pid_path = _state_dir() / "daemon.pid"
    if not pid_path.exists():
        return {"alive": False, "pid": "", "reason": "pid file not found"}
    pid = pid_path.read_text(encoding="utf-8").strip()
    try:
        pid_int = int(pid)
    except ValueError:
        return {"alive": False, "pid": pid, "reason": "pid file unreadable"}
    try:
        if os.name == "nt":
            import ctypes
            import ctypes.wintypes
            PROCESS_QUERY_INFORMATION = 0x0400
            SYNCHRONIZE = 0x00100000
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | SYNCHRONIZE, False, pid_int)
            if handle == 0 or handle is None:
                return {"alive": False, "pid": pid, "reason": "process not found"}
            exit_code = ctypes.wintypes.DWORD()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            kernel32.CloseHandle(handle)
            alive = exit_code.value == 259  # STILL_ACTIVE
        else:
            os.kill(pid_int, 0)
            alive = True
    except (OSError, PermissionError):
        alive = False
    except Exception:
        alive = False
    return {"alive": alive, "pid": pid}


def debug_system(bus: Any, registry: Any | None = None) -> dict:
    """系统状态诊断 — daemon + agent 统计 + bus 状态/游标 + memory 水位。

    替代 event_flow_probe / 手动查 state。
    """
    result: dict[str, Any] = {"ok": True, "time": datetime.now().isoformat()}

    # daemon
    result["daemon"] = _daemon_status()

    # agent 统计 (registry 可用时)
    if registry is not None:
        try:
            agents = registry.list_agents()
            by_status: dict[str, int] = {}
            by_template: dict[str, int] = {}
            for a in agents:
                st = getattr(getattr(a, "status", None), "value", "?")
                by_status[st] = by_status.get(st, 0) + 1
                by_template[getattr(a, "template_id", "?")] = \
                    by_template.get(getattr(a, "template_id", "?"), 0) + 1
            result["agents"] = {
                "total": len(agents),
                "by_status": by_status,
                "by_template": by_template,
            }
        except Exception as exc:
            result["agents"] = {"error": str(exc)}

    # bus 状态 + 消费者游标
    try:
        stats = bus.stats()
        result["bus"] = {
            "total": stats.get("total", 0),
            "by_status": stats.get("by_status", {}),
            "consumers": stats.get("consumers", {}),
        }
    except Exception as exc:
        result["bus"] = {"error": str(exc)}


    try:
        wm_path = _state_dir() / "memory_watermarks.json"
        result["memory_watermarks"] = (json.loads(wm_path.read_text(encoding="utf-8"))
                                       if wm_path.exists() else {})
    except Exception as exc:
        result["memory_watermarks"] = {"error": str(exc)}

    # memory 条目数
    try:
        mem_root = PROJECT_ROOT / "memory"
        result["memory_entries"] = sum(1 for _ in mem_root.rglob("*.json")) \
            if mem_root.exists() else 0
    except Exception:
        result["memory_entries"] = -1

    # pending_reviews (高价值评审挂起)
    try:
        pending_root = _state_dir() / "pending_reviews"
        result["pending_reviews"] = len(list(pending_root.glob("*.json"))) \
            if pending_root.exists() else 0
    except Exception:
        result["pending_reviews"] = -1

    return result


# ═══════════════════════════════════════════════════════════
# 3. 协作/异常监控
# ═══════════════════════════════════════════════════════════

def debug_collab() -> dict:
    """协作/异常监控 — collab_state 目录 + poison + bus 失败审计。

    替代 collab_monitor.py 采样。
    """
    result: dict[str, Any] = {"ok": True, "time": datetime.now().isoformat()}

    # collab_state 目录
    collab_dir = _state_dir() / "collab_state"
    try:
        files = sorted(collab_dir.glob("*.json")) if collab_dir.exists() else []
        collabs = []
        for f in files[-20:]:  # 最近 20 个
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                collabs.append({
                    "id": d.get("collab_id") or d.get("id") or f.stem,
                    "status": d.get("status", "?"),
                    "title": str(d.get("goal") or d.get("title") or "")[:60],
                    "updated": d.get("updated_at", ""),
                })
            except Exception:
                continue
        result["collab_state"] = {"count": len(files), "recent": collabs}
    except Exception as exc:
        result["collab_state"] = {"error": str(exc)}

    # poison 事件 + 失败审计 (bus 里 failed 状态)
    try:
        from src.events.sqlite_bus import SQLiteEventBus
        bus = SQLiteEventBus(str(_state_dir() / "event_bus.db"))
        evts = bus.list_events(after_seq=0, limit=300, order="desc", include_deltas=False)
        failed = [{
            "seq": getattr(e, "seq", 0), "type": str(getattr(e, "type", "")),
            "source": str(getattr(e, "source", "")), "ts": getattr(e, "ts", ""),
        } for e in evts if getattr(e, "status", "") == "failed"][:20]
        poison = [{
            "seq": getattr(e, "seq", 0), "source": str(getattr(e, "source", "")),
            "ts": getattr(e, "ts", ""),
        } for e in evts if "POISON" in str(getattr(e, "type", ""))][:20]
        result["failed_events"] = failed
        result["poison_events"] = poison
    except Exception as exc:
        result["failed_events"] = {"error": str(exc)}

    return result


# ═══════════════════════════════════════════════════════════
# 4. 全链路自检
# ═══════════════════════════════════════════════════════════

def debug_selfcheck(bus: Any, registry: Any | None = None) -> dict:
    """全链路自检 — 一键健康断言 (秒级, 不触发 LLM)。

    替代 verify_*.py 的快速版: daemon 存活 / agent ready / bus 可读写 / memory 落盘 / 水位。
    逐项返回 {name, ok, detail}。真正发消息验证留给手动 (verify_project_isolation_e2e.py)。
    """
    checks: list[dict] = []

    # 1. daemon 存活
    d = _daemon_status()
    checks.append({"name": "daemon", "ok": d["alive"],
                   "detail": f"pid={d['pid']}" if d["alive"] else "daemon dead"})

    # 2. agent ready
    if registry is not None:
        try:
            ready = sum(1 for a in registry.list_agents()
                        if getattr(getattr(a, "status", None), "value", None) == "ready")
            checks.append({"name": "agent_ready", "ok": ready > 0,
                           "detail": f"{ready} 个 READY agent"})
        except Exception as exc:
            checks.append({"name": "agent_ready", "ok": False, "detail": str(exc)})

    # 3. bus 可写读
    try:
        stats = bus.stats()
        checks.append({"name": "bus", "ok": True,
                       "detail": f"total={stats.get('total')} by_status={stats.get('by_status')}"})
    except Exception as exc:
        checks.append({"name": "bus", "ok": False, "detail": str(exc)})

    # 4. memory 落盘 (水位 + 条目)
    try:
        wm = _state_dir() / "memory_watermarks.json"
        mem_n = sum(1 for _ in (PROJECT_ROOT / "memory").rglob("*.json")) \
            if (PROJECT_ROOT / "memory").exists() else 0
        checks.append({"name": "memory", "ok": True,
                       "detail": f"watermarks={'有' if wm.exists() else '无'} entries={mem_n}"})
    except Exception as exc:
        checks.append({"name": "memory", "ok": False, "detail": str(exc)})

    # 5. 最近有 agent 活动 (agent_report)
    try:
        evts = bus.list_events(after_seq=0, limit=50, order="desc", include_deltas=False)

        #   protocol_type = agent_report — 两处都查
        last_report = next((str(getattr(e, "ts", "")) for e in evts
                            if "assistant_text" in str(getattr(e, "type", ""))
                            or str(getattr(e, "protocol_type", "")) == "agent_report"),
                           None)
        checks.append({"name": "last_agent_activity", "ok": last_report is not None,
                       "detail": last_report or "无 agent 活动"})
    except Exception as exc:
        checks.append({"name": "last_agent_activity", "ok": False, "detail": str(exc)})

    all_ok = all(c["ok"] for c in checks)
    return {"ok": all_ok, "time": datetime.now().isoformat(), "checks": checks,
            "passed": sum(1 for c in checks if c["ok"]), "total": len(checks)}
