"""manager 收件箱 (39 c, 2026-08-05 CM-2) — worker 汇报/请求定向落盘。

背景: worker 能发 (report_result/request_manager → 事件), 但 manager 收不到 —
TASK_PHASE_COMPLETE/AGENT_FAILED 只有协作编排器消费 (且只处理带 collab_id 的),
独立 worker 汇报 / 管理层子 worker 汇报无人接。

方案: 汇报定向到直接 manager (CM-1) + 落盘 state/reports/<manager_id>.jsonl (CM-2)
+ 只读查询 (CM-3) + 不越级强制 (CM-4)。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = _REPO_ROOT / "state" / "reports"

_lock = threading.Lock()


def append_report(manager_id: str, entry: dict) -> None:
    """追加一条汇报/请求到 manager 的收件箱 (jsonl, 原子追加)。"""
    if not manager_id:
        return
    with _lock:
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            f = REPORTS_DIR / f"{manager_id}.jsonl"
            with f.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # 收件箱写失败不致命 (汇报仍经事件总线送达)


def read_inbox(manager_id: str, limit: int = 50) -> list[dict]:
    """读 manager 收件箱最近 N 条 (只读查询, CM-3)。"""
    if not manager_id:
        return []
    f = REPORTS_DIR / f"{manager_id}.jsonl"
    if not f.exists():
        return []
    try:
        lines = f.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return []
    entries: list[dict] = []
    for line in lines[-limit:]:
        try:
            entries.append(json.loads(line))
        except (json.JSONDecodeError, OSError):
            continue
    return entries
