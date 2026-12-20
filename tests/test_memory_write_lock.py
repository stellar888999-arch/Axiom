
#

#   MEMORY_SUMMARY 事件 {summary, workflow_to_seq, trigger}；Manager 从水位拉增量轨迹。
#
# 覆盖:
#   1. MEMORY_SUMMARY → 入库 + 回 MEMORY_SUMMARY_ACK（写锁 = 串行消费）
#   2. 校验: summary 为空 → rejected
#   3. 分类: summary + 轨迹特征 → MemoryType（决策词 → DECISION / 事实词 → FACT）
#   4. 评级: manual > auto 基准 + 因果闭环 + 长度 + 轨迹成败
#   5. 去重: 相似内容 > 0.9 → duplicate，不重复入库
#   6. 冲突: 同 topic 内容不同 → 标记 conflict
#   7. 高价值评审: importance ≥ 阈值 → REVIEW_REQUEST 出口 (23)
#   8. 定级: 高 importance → Level1
#   9. 多 Agent 并发写（串行化）: 多个 source 的事件全部入库无冲突





import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.events.memory_write_lock import MemoryWritePipeline
from src.events.sqlite_bus import SQLiteEventBus
from src.events.types import make_event
from src.memory.memory_manager import MemoryLevel, MemoryManager, MemoryType


@pytest.fixture
def env(tmp_path):
    bus = SQLiteEventBus(tmp_path / "eb.db")
    manager = MemoryManager(base_path=str(tmp_path / "memory"))
    pipe = MemoryWritePipeline(manager, bus, review_threshold=0.85,
                               watermark_path=tmp_path / "watermarks.json")
    return bus, manager, pipe


def _summary_event(source="coding_agent", summary="修复方案：payload key 必须匹配，原因是 Isaac 的 joint_positions",
                   trigger="manual", **extra):
    payload = {"summary": summary, "trigger": trigger}
    payload.update(extra)
    return make_event("MEMORY_SUMMARY", source, payload)


def _publish_trace(bus, source, n, error_at=None, prefix="tool_"):
    """发布 n 条 tool_start/tool_result 轨迹事件，返回**实际**最后 seq。

    tool_start/tool_result 是协议层类型 (不在域注册表) — 走 publish_standard
    (与生产一致: AgentLoop._tool_cb/_tool_result_cb 同路径)。

    prefix: 工具名前缀 (分段测试用 seg1_/seg2_ 区分轨迹段)。
    """
    from src.interaction.protocol import EventType, StandardEvent
    last = 0
    for i in range(n):
        tool = f"{prefix}{i}"
        e1 = bus.publish_standard(StandardEvent(
            source=source, target=None, type=EventType.system_event, priority=2,
            payload={"event_type": "tool_start", "tool": tool}))
        last = max(last, e1.seq)
        ok = not (error_at is not None and i in error_at)
        e2 = bus.publish_standard(StandardEvent(
            source=source, target=None, type=EventType.system_event, priority=2,
            payload={"event_type": "tool_result", "tool": tool, "success": ok}))
        last = max(last, e2.seq)
    return last


# ═══════════════════════════════════════════════════════
# 1. 基本入库 + ACK
# ═══════════════════════════════════════════════════════

def test_memory_summary_saved_and_acked(env):
    bus, manager, pipe = env
    evt = _summary_event()
    bus.publish(evt)

    assert pipe.drain() == 1

    # 入库了
    result = manager.query(keywords=["payload"], limit=10)
    assert result.total == 1
    entry = result.entries[0]
    assert entry.id == f"mem_{evt.id}"
    assert entry.type.value == "experience"
    assert entry.metadata["trigger"] == "manual"

    # ACK 回到 source（target=event.source）

    #   → consume 需限定类型, 否则先读到 MEMORY_SUMMARY 而非 ACK
    ack_events = bus.consume("coding_agent", capabilities=set(),
                             event_types={"MEMORY_SUMMARY_ACK"})
    assert [e.type for e in ack_events] == ["MEMORY_SUMMARY_ACK"]
    ack = ack_events[0]
    assert ack.payload["orig_event_id"] == evt.id
    assert ack.payload["entry_id"] == entry.id
    assert ack.payload["final_importance"] > 0


def test_drain_is_idempotent_and_advances_cursor(env):
    bus, manager, pipe = env
    evt = bus.publish(_summary_event())
    assert pipe.drain() == 1
    # 已 ack → 不再重投 (游标推进)
    assert pipe.drain() == 0

    #   AgentLoop 已不消费 (ev_types 移除) → 直接置 done (曾 keep_pending 等
    #   AgentLoop 收尾 → AgentLoop 抢先置 done → 本流水线读不到 → 记忆不入库)
    done_summaries = [e for e in bus.list_events(after_seq=0, limit=200)
                      if e.type == "MEMORY_SUMMARY" and e.status == "done"]
    assert len(done_summaries) == 1


def test_drain_consumes_as_single_owner(env):
    """ 2026-08-16 竞态回归修复: 流水线是 MEMORY_SUMMARY 唯一消费者 —
    处理即置 done; 曾 keep_pending 供 memory-manager_N AgentLoop 读收条 →
    AgentLoop 抢先置 done (游标快) → 流水线读不到 → 记忆不入库。收条已废弃
    (循环根治), AgentLoop 不再消费, keep_pending 移除。"""
    bus, manager, pipe = env
    evt = bus.publish(_summary_event())
    assert pipe.drain() == 1
    # 事件已 done — AgentLoop 侧 consume 也读不到 (不归它)
    got = bus.consume("memory-manager_7", event_types={"MEMORY_SUMMARY"})
    assert got == []
    assert bus.stats()["by_status"]["done"] == 1


def test_empty_summary_rejected(env):
    bus, manager, pipe = env
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent",
                           {"summary": "   ", "trigger": "auto"}))
    assert pipe.drain() == 1  # 处理了（判定 rejected）
    assert bus.stats()["by_status"]["failed"] == 1

    ack = bus.consume("coding_agent", capabilities=set())[0]
    assert ack.payload["orig_event_id"].startswith("evt_")
    assert "summary 为空" in ack.payload.get("reason", "")


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_classify_decision_and_fact(env):
    bus, manager, pipe = env
    bus.publish(_summary_event(summary="决定采用 ROS2 方案，权衡后不用自研协议"))
    bus.publish(_summary_event(summary="事实：joint_positions 是接口参数，路径是 config/joints.yaml"))
    pipe.drain()
    result = manager.query(limit=10)
    types = {e.type for e in result.entries}
    assert MemoryType.DECISION in types
    assert MemoryType.FACT in types


def test_classify_defaults_to_experience(env):
    bus, manager, pipe = env
    bus.publish(_summary_event(summary="把 sender 的 key 改成了 joint_positions，问题解决"))
    pipe.drain()
    assert manager.query(limit=5).entries[0].type == MemoryType.EXPERIENCE


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_rating_manual_higher_than_auto(env):
    bus, manager, pipe = env
    # 同样结构的内容: manual 主动上报 > auto 自动 (内容不同避免去重)
    bus.publish(_summary_event(summary="cv2 缓存导致崩溃，改成逐帧读取解决，方案是 open seek read close",
                               trigger="manual"))
    bus.publish(_summary_event(summary="v10 训练中断，原因是缓存累积，方案是调整读取方式",
                               trigger="auto"))
    pipe.drain()
    entries = sorted(manager.query(limit=10).entries, key=lambda e: e.importance)
    assert len(entries) == 2
    assert entries[1].importance > entries[0].importance
    assert entries[1].metadata["trigger"] == "manual"


def test_rating_structure_and_length(env):
    _, _, pipe = env
    # 因果闭环 + 长文 → 高分 (可触达评审阈值 0.85)
    full = ("原因：prefix cache 违反导致 400；方案：schema 锁定；修复：归一化。" * 10)
    d = pipe._rate_importance({"summary": full, "trigger": "manual"},
                              {"n_tools": 0, "n_errors": 0})
    assert d == 0.9  # 0.65 + 0.15 + 0.1 (manual 闭环长文 → 触达生产评审阈值 0.9)
    # 短句无结构 → 低分 Archive (length_bonus 小数容差)
    low = pipe._rate_importance({"summary": "跑了个实验", "trigger": "auto"},
                                {"n_tools": 0, "n_errors": 0})
    assert abs(low - 0.5) < 0.01
    # 轨迹有失败 → 踩坑加分 (闭环 0.15 + 失败 0.05 + 多工具 0.03 + length 小数)
    err = pipe._rate_importance({"summary": "问题：接口报错；方案：改 key", "trigger": "auto"},
                                {"n_tools": 5, "n_errors": 2})
    assert abs(err - (0.5 + 0.15 + 0.05 + 0.03)) < 0.01


def test_level_for_importance(env):
    _, _, pipe = env
    assert pipe._level_for(0.8) == MemoryLevel.CORE
    assert pipe._level_for(0.6) == MemoryLevel.EXPERIENCE
    assert pipe._level_for(0.3) == MemoryLevel.ARCHIVE


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_workflow_trace_auto_context(env):
    bus, manager, pipe = env
    last = _publish_trace(bus, "coding_agent", 2, error_at={1})  # tool_1 失败
    bus.publish(_summary_event(summary="工具链跑通，一个工具失败已绕过",
                               workflow_to_seq=last))
    pipe.drain()
    entry = manager.query(keywords=["工具链"], limit=5).entries[0]
    ctx = entry.metadata.get("context", "")
    assert "tool_0" in ctx and "成功" in ctx          # 轨迹摘要自动进 context
    assert "tool_1" in ctx and "失败" in ctx
    assert entry.metadata["workflow_to_seq"] == last


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_watermark_incremental_trace(env):
    bus, manager, pipe = env
    # 第一次汇报: 第一段轨迹 (seg1_*)
    last1 = _publish_trace(bus, "coding_agent", 2, prefix="seg1_")
    bus.publish(_summary_event(summary="第一段：修好了 A", workflow_to_seq=last1))
    assert pipe.drain() == 1
    e1 = manager.query(keywords=["第一段"], limit=5).entries[0]
    assert "seg1_0" in e1.metadata.get("context", "")

    # 第二次汇报: 新轨迹段 — 水位应从 last1 续, 不含第一段轨迹 (防重复输入)
    last2 = _publish_trace(bus, "coding_agent", 2, prefix="seg2_")
    bus.publish(_summary_event(summary="第二段：接着修好了 B", workflow_to_seq=last2))
    assert pipe.drain() == 1
    e2 = manager.query(keywords=["第二段"], limit=5).entries[0]
    ctx2 = e2.metadata.get("context", "")
    assert "seg2_0" in ctx2 and "seg2_1" in ctx2      # 增量区间 = 上次水位之后
    assert "seg1_" not in ctx2

    # 第三次汇报同一 to_seq → 区间空 → context 为空 (轨迹已被水位消费)
    bus.publish(_summary_event(summary="第三段：同一区间不重复", workflow_to_seq=last2))
    assert pipe.drain() == 1
    e3 = manager.query(keywords=["第三段"], limit=5).entries[0]
    assert e3.metadata.get("context", "") == ""


def test_watermark_persisted_across_restart(env, tmp_path):
    bus, manager, pipe = env
    last = _publish_trace(bus, "coding_agent", 2, prefix="before_")
    bus.publish(_summary_event(summary="重启前汇报", workflow_to_seq=last))
    assert pipe.drain() == 1

    # 模拟 daemon 重启: 新 pipeline 同 watermark_path → 水位还在
    pipe2 = MemoryWritePipeline(manager, bus, review_threshold=0.85,
                                watermark_path=tmp_path / "watermarks.json")
    last2 = _publish_trace(bus, "coding_agent", 1, prefix="after_")
    bus.publish(_summary_event(summary="重启后汇报", workflow_to_seq=last2))
    assert pipe2.drain() == 1
    e2 = manager.query(keywords=["重启后"], limit=5).entries[0]
    ctx2 = e2.metadata.get("context", "")
    assert "after_0" in ctx2

    assert "before_" not in ctx2


def test_watermark_per_source_and_project(env):
    bus, manager, pipe = env
    # 两个 agent 各自水位独立
    last_a = _publish_trace(bus, "coding_1", 1)
    last_b = _publish_trace(bus, "coding_2", 1)
    bus.publish(_summary_event(source="coding_1", summary="A 的经验",
                               workflow_to_seq=last_a))
    bus.publish(_summary_event(source="coding_2", summary="B 的经验",
                               workflow_to_seq=last_b))
    assert pipe.drain() == 2
    assert pipe._watermarks["coding_1|"] == last_a
    assert pipe._watermarks["coding_2|"] == last_b


# ═══════════════════════════════════════════════════════
# 5. 去重
# ═══════════════════════════════════════════════════════

def test_duplicate_content_not_saved_twice(env):
    bus, manager, pipe = env
    bus.publish(_summary_event(summary="问题：消息格式不匹配，方案：统一 schema 校验"))
    pipe.drain()
    # 几乎相同的第二条 → duplicate
    bus.publish(_summary_event(summary="问题：消息格式不匹配，方案：统一 schema 校验"))
    pipe.drain()

    result = manager.query(keywords=["消息格式"], limit=10)
    assert result.total == 1  # 只存了一条


# ═══════════════════════════════════════════════════════
# 6. 冲突
# ═══════════════════════════════════════════════════════

def test_conflict_marked_for_same_topic_different_content(env):
    bus, manager, pipe = env

    bus.publish(make_event("MEMORY_SUMMARY", "agent_a", {
        "summary": "结论：ros2 clock 主节点负责全局同步，原因：从节点各自计时导致漂移",
        "trigger": "manual",
    }))
    pipe.drain()
    bus.publish(make_event("MEMORY_SUMMARY", "agent_b", {
        "summary": "结论：ros2 clock 训练数据需归一化，原因：原始尺度导致抖动",
        "trigger": "manual",
    }))
    pipe.drain()

    entries = manager.query(limit=10).entries
    assert len(entries) == 2  # 保留两条
    assert any(e.metadata.get("conflict_with") for e in entries)


# ═══════════════════════════════════════════════════════
# 7. 高价值评审出口 (23)
# ═══════════════════════════════════════════════════════

def test_high_value_experience_triggers_review_request(env):
    bus, manager, pipe = env
    summary = ("原因：prefix cache 不变式被违反导致 DeepSeek 400；"
               "方案：system prompt + schema 写入后 SHA-256 锁定，对话历史 append-only；"
               "修复：api_adapter 加归一化后全链路恢复。" * 3)  # 长结构闭环 → 0.85 ≥ 阈值
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {
        "summary": summary, "trigger": "manual",
    }))
    pipe.drain()

    # REVIEW_REQUEST 定向路由 (capability="review") → 只有声明 review 能力的消费者可见
    events = bus.consume("scheduler", capabilities={"review"})
    assert any(e.type == "REVIEW_REQUEST" for e in events)
    review = next(e for e in events if e.type == "REVIEW_REQUEST")
    assert review.payload["entry_type"] == "experience"
    assert review.payload["round_limit"] == 3

    assert manager.query(keywords=["prefix"], limit=5).total == 0


def test_low_value_does_not_trigger_review(env):
    bus, manager, pipe = env
    bus.publish(make_event("MEMORY_SUMMARY", "agent", {
        "summary": "跑了个实验", "trigger": "auto",
    }))
    pipe.drain()
    events = bus.consume("scheduler", capabilities={"review"})
    assert all(e.type != "REVIEW_REQUEST" for e in events)


# ═══════════════════════════════════════════════════════
# 9. 多 Agent 并发写 = 串行写锁
# ═══════════════════════════════════════════════════════

def test_concurrent_agents_all_writes_serialized(env):
    bus, manager, pipe = env
    agents = ["coding_agent", "experiment_agent", "planner_agent", "research_agent"]
    for i, agent in enumerate(agents):
        bus.publish(make_event("MEMORY_SUMMARY", agent, {
            "summary": f"agent_{agent} 的经验：第 {i} 次迭代发现 queue 溢出，方案：限流",
            "trigger": "manual",
        }))

    assert pipe.drain() == 4  # 全部串行处理

    entries = manager.query(tags=["queue"], limit=10).entries
    assert len(entries) == 4
    # 每个 source 都收到自己的 ACK
    for agent in agents:
        acks = bus.consume(agent, capabilities=set())
        assert any(e.type == "MEMORY_SUMMARY_ACK" for e in acks), agent


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def _pending_request_id(pipe):
    """从 pending_reviews/ 拿 REVIEW_REQUEST 的事件 id（评审小组回执 request_id）。"""
    files = list(pipe.pending_root.glob("*.json"))
    assert len(files) == 1
    return files[0].stem


def _high_value_experience(bus, source="coding_agent"):
    summary = ("原因：prefix cache 被违反导致 DeepSeek 400；方案：schema 锁定；"
               "修复：api_adapter 加归一化。" * 4)
    return bus.publish(make_event("MEMORY_SUMMARY", source, {
        "summary": summary, "trigger": "manual",
    }))


def test_review_result_pass_lands_as_core(env):
    bus, manager, pipe = env
    _high_value_experience(bus)
    pipe.drain()

    assert manager.query(keywords=["prefix"], limit=5).total == 0
    request_id = _pending_request_id(pipe)

    # 评审小组 (review.py _publish_result) 回 REVIEW_RESULT: target=memory_manager 直连
    bus.publish(make_event("REVIEW_RESULT", "scheduler", {
        "request_id": request_id, "verdict": "pass",
        "votes": {"reviewer_0": {"conclusion": "pass"},
                  "reviewer_1": {"conclusion": "pass"}},
        "minority": "",
    }, target="memory_manager"))
    assert pipe.drain() == 1

    entry = manager.query(keywords=["prefix"], limit=5).entries[0]
    assert entry.level == MemoryLevel.CORE          # pass → 高置信定级
    assert entry.confidence == 0.7
    assert entry.metadata["review"]["verdict"] == "pass"
    assert not list(pipe.pending_root.glob("*.json"))  # pending 已清理


def test_review_result_reject_archives(env):
    bus, manager, pipe = env
    _high_value_experience(bus)
    pipe.drain()
    request_id = _pending_request_id(pipe)

    bus.publish(make_event("REVIEW_RESULT", "scheduler", {
        "request_id": request_id, "verdict": "reject",
        "votes": {"reviewer_0": {"conclusion": "reject"},
                  "reviewer_1": {"conclusion": "reject"}},
        "minority": "reviewer_0; reviewer_1",
    }, target="memory_manager"))
    assert pipe.drain() == 1

    entry = manager.query(keywords=["prefix"], limit=5).entries[0]
    assert entry.level == MemoryLevel.ARCHIVE      # reject → 降级 Archive
    assert entry.confidence == 0.3


def test_review_result_missing_pending_skipped(env):
    """pending 文件缺失（崩溃中间态）→ 保守跳过 + ack(failed=True) 防重投。"""
    bus, manager, pipe = env
    _high_value_experience(bus)
    pipe.drain()

    bus.publish(make_event("REVIEW_RESULT", "scheduler", {
        "request_id": "evt_9999", "verdict": "pass",
        "votes": {}, "minority": "",
    }, target="memory_manager"))
    assert pipe.drain() == 0                        # 未处理（processed 不加）
    assert bus.stats()["by_status"]["failed"] == 1  # 已 ack(failed) 留审计


# ═══════════════════════════════════════════════════════
# 11. 健壮性 — 历史脏数据 (summary=null) 不击穿去重扫描
# ═══════════════════════════════════════════════════════

def test_duplicate_check_handles_null_content(env):
    import json
    bus, manager, pipe = env
    # 手工写一条 content=null 的历史脏条目
    mem_dir = manager.base_path / "experience" / "experiences"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "mem_dirty.json").write_text(json.dumps({
        "id": "mem_dirty", "type": "experience", "level": 2, "title": "脏数据",
        "content": None, "importance": 0.5, "confidence": 0.5,
        "tags": [], "metadata": {}, "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }, ensure_ascii=False), encoding="utf-8")

    # 新写入不应被脏数据击穿（_find_similar 的 SequenceMatcher 防御）
    bus.publish(_summary_event(summary="问题：新经验，方案：统一校验"))
    assert pipe.drain() == 1


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def test_report_memory_tool_publishes_summary(env):
    from src.interaction.executor import InteractionExecutor

    bus, _, _ = env
    executor = InteractionExecutor(bus)
    result = executor.execute(
        {"name": "report_memory",
         "arguments": {"summary": "手动上报：这个工具链要用 joint_positions 做 key",
                       "context_hint": "receiver.py 报错后改的"}},
        _FakeAgent("coding_1", "coding"))
    assert result.success
    evts = bus.peek("memory_manager", capabilities={"memory"}, limit=10)
    summary_evt = next(e for e in evts if e.type == "MEMORY_SUMMARY")
    assert summary_evt.source == "coding_1"
    assert summary_evt.payload["summary"].startswith("手动上报")
    assert summary_evt.payload["trigger"] == "manual"
    assert "receiver.py" in summary_evt.payload.get("context_hint", "")


def test_report_memory_requires_summary(env):
    from src.interaction.executor import InteractionExecutor

    bus, _, _ = env
    executor = InteractionExecutor(bus)
    result = executor.execute(
        {"name": "report_memory", "arguments": {}}, _FakeAgent("coding_1", "coding"))
    assert not result.success
    assert "summary" in result.error


class _FakeAgent:
    def __init__(self, aid, template, project=""):
        self.id = aid
        self.template_id = template
        self.project = project


# ═══════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════

def _seed_memory(base: Path, project_name: str):
    """在 base/<project_name>/memory 下种 1 条 overview + 1 条 core。"""
    from src.memory.memory_manager import MemoryEntry, MemoryLevel, MemoryType
    mgr = MemoryManager(base_path=str(base / project_name / "memory"))
    mgr.save(MemoryEntry(
        id="ov_1", type=MemoryType.FACT, level=MemoryLevel.OVERVIEW,
        title="项目概览", content=f"{project_name} 是 VLA 项目，用 ROS2 驱动 Isaac",
        importance=0.9, tags=["overview"]))
    mgr.save(MemoryEntry(
        id="core_1", type=MemoryType.EXPERIENCE, level=MemoryLevel.CORE,
        title="joint_positions 经验", content="sender payload key 必须匹配 receiver schema",
        importance=0.8, tags=["joint_positions"]))
    return mgr


def test_memory_read_tool_project_isolated(tmp_path):
    """项目 A 的 agent 调 memory_read → 读项目 A 的 memory, 不读项目根。"""
    import src.tools.base  # noqa: F401  # 先完整加载 base (其末尾注册 workspace_read 工具)
    from src.tools.workspace_read import MemoryReadTool
    _seed_memory(tmp_path, "PROJ_A")
    _seed_memory(tmp_path, "PROJ_B")
    tool = MemoryReadTool()
    # 项目 A 的 caller → 只看到 A 的条目
    r = tool.execute(query="joint", limit=10, _project=str(tmp_path / "PROJ_A"))
    assert r.success
    titles = [e["title"] for e in (r.output or {}).get("entries", [])]
    assert any("joint_positions" in t for t in titles)
    assert not any("B" in t for t in titles)   # 不含 B 的
    # 框架级 (无项目) → 读框架根 memory (DemoLab KB 快照), 不读任何项目的
    r2 = tool.execute(query="joint", limit=10)
    assert r2.success
    titles2 = [e["title"] for e in (r2.output or {}).get("entries", [])]
    assert not any("PROJ_A" in t or "PROJ_B" in t for t in titles2)


def test_executor_injects_project_to_tools(env, tmp_path):
    """executor 调用工具时注入 _project (来自 caller_agent.project, 不可伪造)。"""
    from src.interaction.executor import InteractionExecutor
    bus, _, _ = env
    _seed_memory(tmp_path, "PROJ_A")
    executor = InteractionExecutor(bus)
    agent = _FakeAgent("coding_1", "coding", project=str(tmp_path / "PROJ_A"))
    result = executor.execute(
        {"name": "memory_read", "arguments": {"query": "joint"}}, agent)
    assert result.success
    assert any("joint_positions" in e["title"]
               for e in (result.output or {}).get("entries", []))


def test_build_memory_context_compact_injection(tmp_path):
    """compact 后注入: Level 0 概览 + 相关 Level 1, 放 user 消息 (D2 不碰 system)。"""
    from src.interaction.protocol import EventType, StandardEvent
    from src.agent.loop import AgentLoop
    from src.memory.memory_manager import MemoryLevel
    _seed_memory(tmp_path, "PROJ_A")

    loop = AgentLoop.__new__(AgentLoop)  # 只测 _build_memory_context, 不构造依赖
    loop._current_project = str(tmp_path / "PROJ_A")
    se = StandardEvent(source="human", target="main",
                       type=EventType.human_request, priority=3,
                       payload={"content": "joint_positions 怎么匹配？"}, project="PROJ_A")
    ctx = loop._build_memory_context([se])
    assert "memory-context" in ctx
    assert "项目概览" in ctx                       # Level 0 概览注入
    assert "joint_positions" in ctx                # 相关 Level 1 (关键词检索命中)
    assert "PROJ_A 是 VLA 项目" in ctx
    # 无关键词命中 → 仍有概览 (Level 0 保底)
    se2 = StandardEvent(source="human", target="main",
                        type=EventType.human_request, priority=3,
                        payload={"content": "随便聊聊"}, project="PROJ_A")
    ctx2 = loop._build_memory_context([se2])
    assert "项目概览" in ctx2
    assert loop._memory_base_path().name == "memory"

    loop3 = AgentLoop.__new__(AgentLoop)
    loop3._current_project = ""
    base3 = loop3._memory_base_path()
    assert base3 is not None and base3.name == "memory"


# ═══════════════════════════════════════════════════════

#     MEMORY_SUMMARY 带 project → 写入项目自己的 memory/ (目录自动自举),
#     不再全部堆框架根 (ARM101 实测: 记忆入主项目库, 项目自身 memory 恒空)
# ═══════════════════════════════════════════════════════

def test_project_memory_self_bootstrap(env, tmp_path):
    """带 project 的汇报 → 项目 memory/ 自动创建并落位; 框架根不受污染; ACK 继承 project。"""
    bus, manager, pipe = env
    proj = tmp_path / "projA"
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {
        "summary": "方案：项目 A 的接口调整；原因：字段不匹配；修复：归一化。",
        "trigger": "auto",
    }, project=str(proj)))
    assert pipe.drain() == 1

    # 项目库自动自举 (MemoryManager 构造即建目录) + 条目落位
    proj_mgr = MemoryManager(base_path=str(proj / "memory"))
    assert proj_mgr.query(keywords=["接口"], limit=5).total == 1
    # 框架根不落
    assert manager.query(keywords=["接口"], limit=5).total == 0
    # ACK 继承原汇报 project (sender 按项目过滤也能收到, 不留孤儿)
    acks = [e for e in bus.list_events(order="asc") if e.type == "MEMORY_SUMMARY_ACK"]
    assert acks and acks[-1].project == str(proj)


def test_global_event_stays_in_framework_root(env):
    """无 project (全局 worker) → 仍落框架根 memory (行为不变)。"""
    bus, manager, pipe = env
    bus.publish(_summary_event(source="coding:g", summary="全局 worker 经验：缓存命中率提升。",
                               trigger="auto"))
    assert pipe.drain() == 1
    assert manager.query(keywords=["缓存"], limit=5).total == 1


def test_project_review_result_lands_in_project(env, tmp_path):
    """高价值经验带 project → 评审 pass 后落回项目自己的 memory/ (曾全落框架根)。"""
    bus, manager, pipe = env
    proj = tmp_path / "projB"
    summary = ("原因：跨项目 memory 混库；方案：按 project 落位；修复：pipeline 目标库解析。"
               "高价值评审闭环验证。" * 3)
    bus.publish(make_event("MEMORY_SUMMARY", "coding_agent", {
        "summary": summary, "trigger": "manual",
    }, project=str(proj)))
    assert pipe.drain() == 1
    assert manager.query(keywords=["混库"], limit=5).total == 0  # 挂起未入库
    request_id = _pending_request_id(pipe)

    bus.publish(make_event("REVIEW_RESULT", "scheduler", {
        "request_id": request_id, "verdict": "pass",
        "votes": {"reviewer_0": {"conclusion": "pass"},
                  "reviewer_1": {"conclusion": "pass"}},
        "minority": "",
    }, target="memory_manager", project=str(proj)))
    assert pipe.drain() == 1

    proj_mgr = MemoryManager(base_path=str(proj / "memory"))
    entries = proj_mgr.query(keywords=["混库"], limit=5).entries
    assert len(entries) == 1
    assert entries[0].level == MemoryLevel.CORE       # pass → 高置信定级
    assert manager.query(keywords=["混库"], limit=5).total == 0  # 框架根无
