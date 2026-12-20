"""
跨进程文件锁 (49 D: daemon ↔ api_server 共享文件并发写安全, 2026-08-06).

背景: 进程内锁有 (threading.Lock/RLock + 原子写), 但跨进程无锁 —
daemon (AgentThreadPool) 和 api_server (HTTP 线程池) 同时写 agent_tokens.json /
collab_state / registry.db → 撕裂/丢失。

方案: 每文件一个 .lock 旁路文件，Windows msvcrt.locking / POSIX fcntl.flock，
配合原子写 (tmp→rename) 构成跨进程写安全。

使用:
    with FileLock("/path/to/file.json", timeout=5):
        # 读-改-写

限制: 锁作用于 .lock 旁路文件（避免 replace 换 inode 失效），不是目标文件本身。
     所有写路径必须统一走锁 → 否则无效。锁粒度是整个文件级别。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


class FileLock:
    """跨进程文件锁 — Windows msvcrt / POSIX fcntl。

    Usage:
        with FileLock("state/agent_tokens.json") as lock:
            if lock.acquired:
                data = read()
                data["new"] = "value"
                write(data)

    在 Windows 上，msvcrt.locking 锁定的是文件句柄 → 必须用旁路 .lock 文件，
    否则目标文件 replace 换 inode 后锁失效。POSIX fcntl.flock 同理。
    """

    def __init__(self, target_path: str | Path, timeout: float = 5.0):
        self.target = Path(target_path)
        # 旁路锁文件: target.ext → target.ext.lock
        self.lock_path = self.target.parent / f"{self.target.name}.lock"
        self.timeout = max(0.1, timeout)
        self.acquired = False
        self._fh = None

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(self, *args) -> None:
        self.release()

    def acquire(self) -> bool:
        """获取锁（阻塞最多 timeout 秒）。返回 True=成功。"""
        if self.acquired:
            return True
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + self.timeout
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                self._fh = open(self.lock_path, "w")
                if sys.platform == "win32":
                    import msvcrt
                    # D-3 (2026-08-06 审查修): 曾 LK_LOCK 阻塞~10s 无视 timeout →
                    #   死锁风险。现 LK_NBLCK (非阻塞) + 循环退避。
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    # D-3: LOCK_EX|LOCK_NB 非阻塞 → BlockingIOError → 退避重试
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.acquired = True
                return True
            except (IOError, OSError) as e:
                last_err = e
                if self._fh:
                    try:
                        self._fh.close()
                    except Exception:
                        pass
                    self._fh = None
                time.sleep(0.05)  # 50ms 退避
            except Exception:
                if self._fh:
                    try:
                        self._fh.close()
                    except Exception:
                        pass
                    self._fh = None
                raise
        if last_err:
            raise TimeoutError(
                f"获取文件锁超时 ({self.timeout}s): {self.lock_path} — {last_err}")
        return False

    def release(self) -> None:
        """释放锁。"""
        if not self.acquired:
            return
        try:
            if sys.platform == "win32":
                import msvcrt
                if self._fh and not self._fh.closed:
                    try:
                        # seek to start needed for unlock on Windows
                        self._fh.seek(0)
                        msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
            else:
                import fcntl
                if self._fh and not self._fh.closed:
                    try:
                        fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        pass
        finally:
            self.acquired = False
            if self._fh:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None
