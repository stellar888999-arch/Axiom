"""测试全局隔离 (H14 残留修, 2026-08-06)。

问题: 13 个测试文件注册 agent (register_core/spawn_worker/spawn_temporary) →
  AgentRegistry._register → issue_token 写全局 `state/agent_tokens.json` (生产),
  每次新增 agent id 都追加条目 → 全量测试持续污染生产 token 文件。

修复: autouse fixture 把 tokens 模块的存储文件隔离到每测试 tmp_path,
  所有测试的 issue_token / resolve_identity 都落在 tmp, 不再碰生产。

注意: 若某测试断言 HTTP 鉴权走 _authenticate→resolve_identity, 需要在本 fixture
  之后预写 tmp token (见 test_api_endpoints 的 _isolate_settings 模式), 否则 401。
"""

from __future__ import annotations

import pytest

import src.agent.tokens as _tokens


@pytest.fixture(autouse=True)
def _isolate_agent_tokens(tmp_path, monkeypatch):
    """每个测试独立 token 文件 (tmp_path) — 防写生产 state/agent_tokens.json。"""
    monkeypatch.setattr(_tokens, "AGENT_TOKENS_FILE",
                        tmp_path / "agent_tokens.json")
    monkeypatch.setattr(_tokens, "_cache", None)  # 防跨测试缓存生产 token
    yield


@pytest.fixture(autouse=True)
def _isolate_usage_stats(tmp_path, monkeypatch):
    """2026-08-15: usage 统计落盘隔离 — 防测试进程 record() 覆盖生产
    state/usage_stats.json (曾: service.complete → usage_stats.record 用默认
    相对路径 "state" 落盘 → 全量测试把生产累计清零, 命中率统计丢失)。

    与 token 隔离同模式: 每个测试把 _STATE_DIR 指到 tmp_path, 不碰生产。
    """
    import src.deepseek.usage_stats as _usage
    monkeypatch.setattr(_usage, "_STATE_DIR", tmp_path)
    _usage.reset()
    yield


@pytest.fixture(autouse=True)
def _join_collab_threads(tmp_path, monkeypatch):
    """P2 (2026-08-06): 所有 CollaborationOrchestrator 测试结束 join 后台线程。

    曾 collab-summary 后台线程 (daemon) 在 pytest 拆除 tmp_path 后仍写 state 文件 →
    Windows PermissionError → test_collaboration flaky (单跑失败/全量偶发)。
    拦截 __init__ 收集实例, teardown 逐个 shutdown() join。
    依赖 tmp_path (仅排序) — 保证 join 在 tmp_path 拆除**之前**执行, 线程能写完 state。
    """
    from src.agent import collaboration as _collab
    instances: list = []
    orig_init = _collab.CollaborationOrchestrator.__init__

    def _tracking_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(_collab.CollaborationOrchestrator, "__init__",
                        _tracking_init)
    yield
    for inst in instances:
        try:
            inst.shutdown(timeout=3.0)
        except Exception:
            pass
