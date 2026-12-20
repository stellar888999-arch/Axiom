# 跨进程文件锁测试 (49 D: FileLock 并发安全, 2026-08-06)
#
# 覆盖:
#   1. FileLock acquire/release 上下文管理器
#   2. 同文件双锁互斥 (跨线程模拟跨进程)
#   3. timeout 触发 TimeoutError
#   4. 释放后可重新获取

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.concurrency.file_lock import FileLock


def test_lock_acquire_release(tmp_path):
    """基本 acquire/release — 上下文管理器。"""
    target = tmp_path / "test.json"
    target.write_text("{}")
    with FileLock(target) as lock:
        assert lock.acquired
        target.write_text('{"modified": true}')
    assert not lock.acquired  # 退出 with 后释放


def test_lock_exclusive(tmp_path):
    """同文件双锁互斥 — 第二个锁在 timeout 内拿不到。"""
    target = tmp_path / "shared.json"
    target.write_text("{}")

    lock1 = FileLock(target, timeout=1)
    lock1.acquire()
    assert lock1.acquired

    lock2 = FileLock(target, timeout=0.5)
    with pytest.raises(TimeoutError):
        lock2.acquire()

    lock1.release()
    # 释放后可重新获取
    lock2.acquire()
    assert lock2.acquired
    lock2.release()


def test_lock_cross_thread(tmp_path):
    """跨线程锁互斥 — 模拟跨进程场景。"""
    target = tmp_path / "cross.json"
    target.write_text("{}")
    results = []

    def writer(thread_id: int):
        try:
            with FileLock(target, timeout=3):
                # 模拟读-改-写
                data = target.read_text()
                time.sleep(0.1)  # 持锁期间
                target.write_text(f"{{written_by: thread_{thread_id}}}")
                results.append(f"ok_{thread_id}")
        except TimeoutError:
            results.append(f"timeout_{thread_id}")

    t1 = threading.Thread(target=writer, args=(1,))
    t2 = threading.Thread(target=writer, args=(2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # 两个线程都应成功 (序列化执行)
    assert "ok_1" in results
    assert "ok_2" in results
    # 文件内容应有且仅有一个线程的结果 (后写的覆盖)
    content = target.read_text()
    assert "written_by" in content


def test_lock_timeout_error(tmp_path):
    """锁竞争超时 → TimeoutError。"""
    target = tmp_path / "timeout.json"
    target.write_text("{}")
    lock1 = FileLock(target, timeout=0.2)
    lock1.acquire()
    try:
        with pytest.raises(TimeoutError):
            with FileLock(target, timeout=0.1):
                pass  # 拿不到
    finally:
        lock1.release()
