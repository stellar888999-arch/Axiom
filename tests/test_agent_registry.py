
#
# 覆盖:
#   1. 三池注册 (Static Core / Worker / Temporary) + 池身份校验
#   2. 五态生命周期 + 非法迁移拒绝
#   3. waiting 关联 timer (wake_at/timer_event_id)
#   4. VisibilityPolicy 权限过滤
#   5. capability 路由 (resolve_capability)
#   6. checkpoint 原子写 + 读取
#   7. 持久化: 重建 Registry 从 DB 恢复 identity
#   8. cleanup_temporary

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.agent import (
    AgentPool,
    AgentRegistry,
    AgentStatus,
    VisibilityPolicy,
    checkpoint_entries,
    is_valid_transition,
)
from src.agent.models import next_agent_id


@pytest.fixture
def reg(tmp_path):
    return AgentRegistry(
        db_path=tmp_path / "registry.db",
        checkpoint_root=tmp_path / "checkpoints",
    )


# ═══════════════════════════════════════════════════════
# 1. 三池注册
# ═══════════════════════════════════════════════════════

def test_three_pool_registration(reg):
    main = reg.register_core("main", "主协调")
    coder = reg.spawn_worker("coding", "代码手", manager_id=main.id)
    reviewer = reg.spawn_temporary("research", "reviewer_0", manager_id=main.id)

    assert main.pool == AgentPool.STATIC_CORE
    assert coder.pool == AgentPool.WORKER
    assert reviewer.pool == AgentPool.TEMPORARY
    assert main.status == AgentStatus.CREATED


def test_pool_identity_enforced(reg):
    """coding 是 worker 池模板 → 不能 register_core (Static Core 只收 static_core 模板)。"""
    with pytest.raises(ValueError):
        reg.register_core("coding", "不该在这")


def test_ids_are_unique(reg):
    """53_AGENT_ID_REFACTOR (2026-08-14): 自描述 id — 全局 worker 首个 coding:g,
    同模板再 spawn → coding:g2 (带序号), 项目实例 role@project, 临时 role:uuid8。"""
    a = reg.spawn_worker("coding", "a")
    b = reg.spawn_worker("coding", "b")
    assert a.id != b.id
    assert a.id == "coding:g"
    assert b.id == "coding:g2"


def test_next_agent_id_skips_occupied():
    assert next_agent_id("coding", set()) == "coding:g"
    assert next_agent_id("coding", {"coding:g"}) == "coding:g2"
    # 项目实例: role@project (冲突加 -2)
    assert next_agent_id("main", {"main@PROJ_A"}, project="PROJ_A") == "main@PROJ_A-2"
    # 临时实例: uuid 唯一
    t1 = next_agent_id("research", set(), temporary=True)
    t2 = next_agent_id("research", set(), temporary=True)
    assert t1 != t2 and t1.startswith("research:")


def test_next_agent_id_project_key_sanitized():
    """项目路径末段 → id 短名 (非法字符替换), 路径变化不换号 (末段不变)。"""
    from src.agent.models import _project_key
    assert _project_key(r"D:\C盘\Users\demo\Desktop\DemoArm") == "DemoArm"
    assert _project_key("E2E_TEST_PROJ_A") == "E2E_TEST_PROJ_A"
    assert _project_key("") == "root"


def test_templates_loaded_from_defaults(reg):
    assert set(reg.templates.keys()) >= {"main", "planner", "memory_manager", "coding"}


# ═══════════════════════════════════════════════════════
# 2. 五态生命周期
# ═══════════════════════════════════════════════════════

def test_full_lifecycle_walk(reg):
    coder = reg.spawn_worker("coding", "代码手")
    assert coder.status == AgentStatus.CREATED

    coder = reg.transition(coder.id, AgentStatus.READY)
    assert coder.status == AgentStatus.READY
    coder = reg.transition(coder.id, AgentStatus.RUNNING)
    assert coder.status == AgentStatus.RUNNING
    coder = reg.transition(coder.id, AgentStatus.PAUSED)
    assert coder.status == AgentStatus.PAUSED
    coder = reg.transition(coder.id, AgentStatus.READY)  # 从 checkpoint 恢复
    coder = reg.transition(coder.id, AgentStatus.TERMINATED)
    assert coder.status == AgentStatus.TERMINATED


def test_invalid_transition_rejected(reg):
    coder = reg.spawn_worker("coding", "代码手")
    # created → running 非法（必须经 ready）
    with pytest.raises(ValueError):
        reg.transition(coder.id, AgentStatus.RUNNING)
    # terminated 后不能复活
    reg.transition(coder.id, AgentStatus.READY)
    reg.transition(coder.id, AgentStatus.TERMINATED)
    with pytest.raises(ValueError):
        reg.transition(coder.id, AgentStatus.READY)


def test_is_valid_transition_table():
    assert is_valid_transition(AgentStatus.CREATED, AgentStatus.READY)
    assert not is_valid_transition(AgentStatus.TERMINATED, AgentStatus.READY)
    assert is_valid_transition(AgentStatus.RUNNING, AgentStatus.WAITING)


def test_unknown_agent_keyerror(reg):
    with pytest.raises(KeyError):
        reg.transition("ghost", AgentStatus.READY)


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_waiting_stores_timer_then_clears_on_wake(reg):
    coder = reg.spawn_worker("coding", "代码手")
    reg.transition(coder.id, AgentStatus.READY)
    reg.transition(coder.id, AgentStatus.RUNNING)

    coder = reg.transition(coder.id, AgentStatus.WAITING,
                           wake_at="2026-08-01T18:00:00", timer_event_id="evt_0009")
    assert coder.wake_at == "2026-08-01T18:00:00"
    assert coder.timer_event_id == "evt_0009"

    coder = reg.transition(coder.id, AgentStatus.READY)
    assert coder.wake_at is None
    assert coder.timer_event_id is None


def test_set_timer_reconciliation(reg):
    """恢复时先读 Agent 表 wake_at，再对账 events 表找 check_cmd (S8)。"""
    coder = reg.spawn_worker("coding", "代码手")
    agent = reg.set_timer(coder.id, "2026-08-01T19:00:00", "evt_0020")
    assert agent.wake_at == "2026-08-01T19:00:00"
    assert agent.timer_event_id == "evt_0020"
    assert reg.get(coder.id).timer_event_id == "evt_0020"


# ═══════════════════════════════════════════════════════
# 4. VisibilityPolicy
# ═══════════════════════════════════════════════════════

def test_visibility_manager_can_see_own_agents():
    vis = VisibilityPolicy(default="manager_only")
    from src.agent.models import AgentIdentity
    coder = AgentIdentity(id="coding_1", template_id="coding", name="c",
                          role="coding_agent", manager_id="main")
    assert vis.can_see("main", coder)          # manager 可见
    assert vis.can_see("coding_1", coder)      # 自己可见
    assert not vis.can_see("experiment_agent", coder)  # 其他 agent 不可见


def test_visibility_allow_list():
    vis = VisibilityPolicy(default="manager_only", allow={
        "coding_agent": ["experiment_agent"],   # experiment_agent 可看 coding_agent
    })
    from src.agent.models import AgentIdentity
    coder = AgentIdentity(id="coding_1", template_id="coding", name="c",
                          role="coding_agent", manager_id="main")
    assert vis.can_see("experiment_agent", coder)
    assert not vis.can_see("planner_agent", coder)  # 不在 allow 列表


# ═══════════════════════════════════════════════════════
# 5. capability 路由
# ═══════════════════════════════════════════════════════

def test_resolve_capability_finds_eligible(reg):
    reg.spawn_worker("experiment", "exp1", manager_id="main")
    reg.spawn_worker("experiment", "exp2", manager_id="main")
    reg.spawn_worker("coding", "coder", manager_id="main")

    eligible = reg.resolve_capability("evaluation", viewer_id="main")
    # 只返回 ready/running 的 agent — 刚 spawn 都是 created
    assert eligible == []
    for a in reg.list_agents():
        if a.role == "experiment_agent":
            reg.transition(a.id, AgentStatus.READY)
    eligible = reg.resolve_capability("evaluation", viewer_id="main")
    assert len(eligible) == 2
    assert all("evaluation" in a.capabilities for a in eligible)


def test_resolve_capability_respects_visibility(reg):
    from src.agent.models import AgentIdentity
    coder = reg.spawn_worker("coding", "coder", manager_id="main")
    reg.transition(coder.id, AgentStatus.READY)
    # 默认 manager_only: 其他 agent 视角看不到 coder → 无结果
    assert reg.resolve_capability("debug", viewer_id="planner_agent") == []
    # main 视角可见
    assert len(reg.resolve_capability("debug", viewer_id="main")) == 1


# ═══════════════════════════════════════════════════════
# 6. checkpoint (28 S9 原子写)
# ═══════════════════════════════════════════════════════

def test_checkpoint_atomic_write_and_load(reg):
    coder = reg.spawn_worker("coding", "代码手")
    reg.transition(coder.id, AgentStatus.READY)
    reg.transition(coder.id, AgentStatus.RUNNING)

    ckpt = checkpoint_entries(
        reg.get(coder.id),
        task_state={"phase": "plan"},
        todo=["修复 V10e", "重启训练"],
        key_conclusions=["VideoCapture 缓存是根因"],
        memory_retrieval_keys=["v10", "cv2"],
    )
    path = reg.save_checkpoint(coder.id, ckpt)
    assert path.exists() and path.suffix == ".json"
    # 原子写: 无 .tmp 残留
    assert not list(reg.checkpoint_root.rglob("*.tmp"))

    loaded = reg.load_checkpoint(coder.id)
    assert loaded["todo"] == ["修复 V10e", "重启训练"]
    assert loaded["task_state"]["phase"] == "plan"
    assert loaded["agent_id"] == coder.id


def test_checkpoint_restore_into_transition(reg):
    coder = reg.spawn_worker("coding", "代码手")
    reg.transition(coder.id, AgentStatus.READY)
    reg.transition(coder.id, AgentStatus.RUNNING)
    reg.transition(coder.id, AgentStatus.PAUSED,
                   checkpoint=checkpoint_entries(reg.get(coder.id), {}, ["续跑"], [], []))
    assert len(reg.list_checkpoints(coder.id)) == 1
    reg.transition(coder.id, AgentStatus.READY)
    assert reg.get(coder.id).status == AgentStatus.READY


# ═══════════════════════════════════════════════════════
# 7. 持久化 (Identity 永久)
# ═══════════════════════════════════════════════════════

def test_registry_persistence_across_instances(tmp_path):
    reg1 = AgentRegistry(db_path=tmp_path / "registry.db",
                         checkpoint_root=tmp_path / "ckpt")
    main = reg1.register_core("main", "主协调")
    coder = reg1.spawn_worker("coding", "代码手", manager_id=main.id)
    reg1.transition(coder.id, AgentStatus.READY)   # created → ready 必须显式走
    reg1.transition(coder.id, AgentStatus.RUNNING)

    reg2 = AgentRegistry(db_path=tmp_path / "registry.db",
                         checkpoint_root=tmp_path / "ckpt")
    restored = reg2.get(coder.id)
    assert restored is not None
    assert restored.status == AgentStatus.RUNNING
    assert restored.manager_id == main.id


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_cleanup_temporary_terminates_only_temp(reg):
    reg.spawn_worker("coding", "long_lived", manager_id="main")
    r1 = reg.spawn_temporary("research", "reviewer_0", manager_id="main")
    r2 = reg.spawn_temporary("research", "reviewer_1", manager_id="main")

    n = reg.cleanup_temporary()
    assert n == 2
    assert reg.get(r1.id).status == AgentStatus.TERMINATED
    assert reg.get(r2.id).status == AgentStatus.TERMINATED
    # worker 不受影响
    long_lived = reg.list_agents(pool=AgentPool.WORKER)[0]
    assert long_lived.status != AgentStatus.TERMINATED


def test_stats(reg):
    reg.spawn_worker("coding", "a")
    reg.spawn_worker("coding", "b")
    stats = reg.stats()
    assert stats["total"] == 2
    assert stats["by_status"]["created"] == 2
    assert stats["by_pool"]["worker"] == 2


# ═══════════════════════════════════════════════════════
# 9. hide_terminated + delete_agent (B5, 2026-08-06)
# ═══════════════════════════════════════════════════════

def test_list_agents_hide_terminated(reg):
    alive = reg.spawn_worker("coding", "alive")
    reg.transition(alive.id, AgentStatus.READY)
    dead = reg.spawn_worker("research", "dead")
    reg.transition(dead.id, AgentStatus.TERMINATED)

    all_agents = reg.list_agents()
    ids = {a.id for a in all_agents}
    assert alive.id in ids and dead.id in ids  # 默认不过滤

    hidden = reg.list_agents(hide_terminated=True)
    hidden_ids = {a.id for a in hidden}
    assert alive.id in hidden_ids
    assert dead.id not in hidden_ids  # 死 agent 被隐藏


def test_delete_agent_requires_terminated(reg):
    alive = reg.spawn_worker("coding", "alive")
    with pytest.raises(ValueError):
        reg.delete_agent(alive.id)  # 未终止 → 拒绝
    assert reg.get(alive.id) is not None  # 未被删

    dead = reg.spawn_worker("research", "dead")
    reg.transition(dead.id, AgentStatus.TERMINATED)
    assert reg.delete_agent(dead.id) is True
    assert reg.get(dead.id) is None  # 已物理删除
    assert dead.id not in {a.id for a in reg.list_agents()}


def test_delete_agent_missing_returns_false(reg):
    assert reg.delete_agent("nonexistent_1") is False
