"""per-agent token / 会话身份 (S8, 2026-08-05) — 替代单系统 token。

问题 (42 R2 / S8): 曾单系统 token (state/agent_token.txt), 能读文件者可冒充任意 agent。
方案: 每 agent 独立 token — registry 签发时存 `state/agent_tokens.json` {agent_id: token},
       api_server 校验 X-Agent-Token 匹配某 agent → 识别调用者身份 → 端点按角色强制。

- 签发: registry._register → issue_token(agent_id) (幂等)
- 校验: api_server._authenticate(headers) → resolve_identity(token) → agent_id
- 兼容: 旧 state/agent_token.txt 仍视为 main (bootstrap / 向后兼容, 迁移期)
"""
from __future__ import annotations

import json
import secrets
import threading

from src.paths import PROJECT_ROOT

# P3-15 (2026-08-06): 统一用 PROJECT_ROOT — 曾自派生 _REPO_ROOT 与 src/paths 两套
#   根路径推导易漂移。state/ 子目录由调用方 mkdir (issue_token/_save 均已 ensure)。
AGENT_TOKENS_FILE = PROJECT_ROOT / "state" / "agent_tokens.json"
LEGACY_SYSTEM_TOKEN_FILE = PROJECT_ROOT / "state" / "agent_token.txt"

_lock = threading.Lock()
_cache: dict[str, str] | None = None
_cache_mtime: float = 0  # D-1: 文件修改时间 → cache 失效检测


def _load() -> dict[str, str]:
    """加载 tokens (cache + mtime 失效检测, D-1)。"""
    global _cache, _cache_mtime
    try:
        mtime = AGENT_TOKENS_FILE.stat().st_mtime if AGENT_TOKENS_FILE.exists() else 0
    except OSError:
        mtime = 0
    if _cache is not None and mtime == _cache_mtime:
        return _cache
    # 缓存过期或首次加载 → 读盘
    if AGENT_TOKENS_FILE.exists():
        try:
            _cache = json.loads(AGENT_TOKENS_FILE.read_text(encoding="utf-8"))
            _cache_mtime = mtime
        except (json.JSONDecodeError, OSError):
            _cache = {}
            _cache_mtime = 0
    else:
        _cache = {}
        _cache_mtime = 0
    return _cache


def _save(tokens: dict[str, str]) -> None:
    """原子写 — tmp→rename, 调用方已持 FileLock + threading._lock。

    D-1 (2026-08-06 审查修): 写后更新 cache + mtime, 下次 _load 命中缓存不会读到旧值。
    """
    global _cache, _cache_mtime
    AGENT_TOKENS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = AGENT_TOKENS_FILE.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(tokens, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(AGENT_TOKENS_FILE)
    _cache = dict(tokens)  # 写后同步缓存
    _cache_mtime = AGENT_TOKENS_FILE.stat().st_mtime


def issue_token(agent_id: str) -> str:
    """为新 agent 签发 token (幂等: 已有则复用)。registry._register 调用。

    D-1 (2026-08-06 审查修): FileLock 包读-改-写整体 — 曾只 _save 锁写,
    _load 用永不过期缓存 → 双进程同时签发同一 token 相互覆盖。
    """
    from src.concurrency.file_lock import FileLock
    with FileLock(AGENT_TOKENS_FILE), _lock:
        tokens = _load()  # D-1: FileLock 内读盘 → 跨进程安全
        if agent_id not in tokens:
            tokens[agent_id] = secrets.token_hex(16)
            _save(tokens)
        return tokens[agent_id]


def token_for(agent_id: str) -> str | None:
    with _lock:
        return _load().get(agent_id)


def revoke_token(agent_id: str) -> None:
    """删除某 agent 的 token (B5, 2026-08-06: 物理删除 agent 时清理其凭据)。"""
    from src.concurrency.file_lock import FileLock
    with FileLock(AGENT_TOKENS_FILE), _lock:
        tokens = _load()
        if agent_id in tokens:
            del tokens[agent_id]
            _save(tokens)


def resolve_identity(token: str) -> str | None:
    """按 token 反查 agent_id (S8: per-agent token → 会话身份)。
    也兼容旧系统 token (LEGACY_SYSTEM_TOKEN_FILE)。
    返回 agent_id 或 None (无效 token)。
    """
    if not token:
        return None
    # 兼容旧系统 token → main
    try:
        if LEGACY_SYSTEM_TOKEN_FILE.exists():
            legacy = LEGACY_SYSTEM_TOKEN_FILE.read_text(encoding="utf-8").strip()
            if token == legacy:
                return "main"
    except OSError:
        pass
    # per-agent token → agent_id
    with _lock:
        for aid, tok in _load().items():
            if tok == token:
                return aid
    return None


def main_token() -> str | None:
    """获取 main agent 的 token (供 /api/auth/main-token B4 端点)。
    main 未签发 (重启新库) → 触发 registry 引导签发 → 返回 token。
    """
    with _lock:
        tokens = _load()
        if "main" in tokens:
            return tokens["main"]
        # 旧系统 token 兼容 (状态转换: 旧 agent_token.txt → new tokens.json)
        try:
            if LEGACY_SYSTEM_TOKEN_FILE.exists():
                legacy = LEGACY_SYSTEM_TOKEN_FILE.read_text(encoding="utf-8").strip()
                if legacy:
                    tokens["main"] = legacy
                    _save(tokens)
                    return legacy
        except OSError:
            pass
    return None
