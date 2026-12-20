# -*- coding: utf-8 -*-
"""②b (2026-08-15 去 OpenCode 化): 终端 PTY 桥 — WebSocket 直连 shell 进程。

替代 opencode server 的 /api/pty/* 终端服务。裸文本桥 (前端 ghostty-web 兼容):
  client → server: 按键文本 → 进程 stdin
  server → client: 进程 stdout/stderr → WS 文本帧 (二进制 JSON 控制帧可选, 缺省无碍)


  曾用 subprocess.Popen(管道) → cmd 检测到管道 = 非交互模式 → 关闭字符回显
  (输入只有回车后整行才显示)。改用 **Windows ConPTY** (pywinpty 3.x,
  包名 winpty: PtyProcess.spawn) — 真正的伪终端 → 交互模式 (提示符+字符回显)。
  依赖: pip install pywinpty。

REST (api_server): POST /api/pty {title, cwd} → {id, title}
                   POST /api/pty/<id>/remove
WS (8766):         /api/pty/<id>/connect?cursor=..&location[directory]=..
                 连接即拿/建会话; 断开即杀进程; 进程退出 → 发提示 + close(1000)。
"""

from __future__ import annotations

import asyncio
import os
import threading
import uuid

import websockets

SESSIONS: dict[str, dict] = {}

#   重连/重建会话后仍要应用) — 与 SESSIONS 分离, 会话重建不丢
_PENDING: dict[str, tuple[int, int]] = {}
_LOCK = threading.Lock()

_LOG_PATH: str = ""


def _log(line: str) -> None:
    """ 2026-08-16: 文件日志 (WMI 启动的 api_server 无 stdout)。"""
    try:
        import os
        global _LOG_PATH
        if not _LOG_PATH:
            _LOG_PATH = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "state", "logs", "pty_bridge.log",
            )
            os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _shell_cmd() -> str:
    if os.name == "nt":
        return os.environ.get("COMSPEC", "cmd.exe")
    return os.environ.get("SHELL", "/bin/sh")


def create_session(title: str = "", cwd: str = "") -> dict:
    sid = uuid.uuid4().hex[:12]
    with _LOCK:
        SESSIONS[sid] = {"proc": None, "title": title, "cwd": cwd}
    return {"id": sid, "title": title}


def remove_session(sid: str) -> bool:
    with _LOCK:
        s = SESSIONS.pop(sid, None)
    if not s:
        return False
    proc = s.get("proc")
    if proc is not None:
        try:
            proc.terminate()
        except Exception:
            pass
    return True


def resize_session(sid: str, rows: int, cols: int) -> bool:
    """ 2026-08-16: ConPTY 尺寸同步 — 前端终端 resize 时调用 (修 Python REPL
    等按终端尺寸渲染的程序提示符错位)。

    较慢 → proc 尚不存在; 且 WS 断开后会话被删, 重连前 resize 会 sid_missing。
    → **总是缓存全局 pending, spawn/重建后应用**。"""
    with _LOCK:
        _PENDING[sid] = (rows, cols)
        s = SESSIONS.get(sid)
        proc = s.get("proc") if s else None
        alive = proc is not None
        exists = s is not None
    _log(f"resize sid={sid} rows={rows} cols={cols} sid_exists={exists} proc_alive={alive} -> pending stored")
    if not alive:
        return False
    try:
        proc.setwinsize(max(rows, 1), max(cols, 1))
        return True
    except Exception:
        return False


def _spawn(s: dict):
    """伪终端 spawn —  2026-08-17 (Linux 迁移, 用户拍板 WSL2 验证):
    双平台 — Windows ConPTY (pywinpty, 2026-08-16 曾 subprocess.Popen 管道无回显)
    / POSIX pty (ptyprocess, 与 pywinpty 同为 pexpect 家族, API 同构:
    spawn/read/write/setwinsize/isalive/terminate)。依赖: winpty (nt) / ptyprocess (posix)。

    **argv 列表** — 按 os.name 分别传参。"""
    if os.name == "nt":
        from winpty import PtyProcess
    else:
        from ptyprocess import PtyProcess

    cwd = s.get("cwd") or None
    cmd = _shell_cmd()
    argv = cmd if os.name == "nt" else [cmd]
    return PtyProcess.spawn(argv, cwd=cwd, dimensions=(40, 120))


async def _handle(ws: websockets.ServerConnection) -> None:
    # websockets ≥14: handler 只收 connection, 路径在 ws.request.path
    path = getattr(getattr(ws, "request", None), "path", "") or ""
    sid = ""
    parts = path.strip("/").split("/")
    for i, p in enumerate(parts):
        if p == "pty" and i + 1 < len(parts):
            sid = parts[i + 1]
            break
    if not sid:
        await ws.close(1008, "missing pty id")
        return

    _log(f"WS connect sid={sid}")
    with _LOCK:
        s = SESSIONS.get(sid)
        if s is None:
            s = {"proc": None, "title": "", "cwd": ""}
            SESSIONS[sid] = s

        pending = _PENDING.pop(sid, None)
        if pending:
            s["pending_size"] = pending
    proc = s["proc"]
    if proc is None or proc.poll() is not None:
        proc = _spawn(s)
        s["proc"] = proc
        _log(f"WS spawn sid={sid}")

        pending = s.get("pending_size")
        if pending:
            try:
                proc.setwinsize(max(pending[0], 1), max(pending[1], 1))
                _log(f"applied pending size sid={sid} rows={pending[0]} cols={pending[1]}")
            except Exception as e:
                _log(f"apply pending size failed sid={sid}: {e}")

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def reader() -> None:

        #   (阻塞读, 返回 bytes; 进程退出/EOF → b"" 或抛错)
        try:
            while True:
                chunk = proc.read(4096)
                if not chunk:
                    break
                loop.call_soon_threadsafe(q.put_nowait, chunk)
        except Exception:
            pass
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=reader, daemon=True).start()

    async def pump() -> None:
        while True:
            chunk = await q.get()
            if chunk is None:
                try:
                    await ws.send("\r\n[进程已退出]\r\n")
                except Exception:
                    pass
                break
            try:
                if isinstance(chunk, bytes):
                    chunk = chunk.decode("utf-8", errors="replace")
                await ws.send(chunk)
            except Exception:
                break

    writer = asyncio.create_task(pump())
    try:
        async for msg in ws:
            data = msg.decode("utf-8", errors="replace") if isinstance(msg, bytes) else msg

            #   错位重叠」): 曾把单个 \r 翻译为 \r\n — 那是 cmd **管道模式**
            #   (2026-08-15) 的补丁; ConPTY 下 \r 由伪终端正确处理 (Enter 执行),
            #   而 Python REPL readline 用 \r 做行重绘 (光标回行首, 不换行) —
            #   翻译后每次输入重绘都下移一行 → 提示符/输入重叠错位。**ConPTY
            #   原样透传, 不再翻译**。
            try:


                #   按平台分别传参 (pywinpty 与 ptyprocess 的 API 同族但有此差异)
                if proc.isalive():
                    if os.name == "nt":
                        proc.write(data)
                    else:
                        proc.write(data.encode("utf-8", errors="replace"))
            except Exception:
                break
    finally:
        writer.cancel()
        remove_session(sid)
        _log(f"WS closed sid={sid}")


def run(port: int = 8766, host: str = "127.0.0.1") -> None:
    """在独立线程中跑 asyncio 事件循环 (由 api_server run_server 启动)。"""
    async def _serve() -> None:
        async with websockets.serve(_handle, host, port, max_size=None):
            await asyncio.Future()  # 永久运行

    asyncio.run(_serve())


def start_bridge_thread(port: int = 8766) -> threading.Thread:
    t = threading.Thread(target=run, kwargs={"port": port}, daemon=True, name="pty-bridge")
    t.start()
    return t
