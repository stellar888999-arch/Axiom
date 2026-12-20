
#
# 覆盖:
#   1. AgentSleepTool 发 AGENT_SLEEP → transition WAITING
#   2. agent_sleep 缺 agent_id → fail
#   3. duration_s 超出范围 → fail

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest import mock

from src.tools.base import AgentSleepTool


def test_sleep_tool_spec():
    """AgentSleepTool 有合法 spec。"""
    tool = AgentSleepTool()
    assert tool.name == "agent_sleep"
    assert tool.spec.name == "agent_sleep"
    assert "agent_id" in tool.spec.input_schema.get("required", [])


def test_sleep_missing_agent_id():
    """缺 agent_id → fail。"""
    tool = AgentSleepTool()
    result = tool.execute(agent_id="")
    assert not result.success
    assert "agent_id" in result.error


def test_sleep_invalid_duration():
    """duration_s 超范围 → fail。"""
    tool = AgentSleepTool()
    # 在 registry/bus 调用前先检查参数
    r1 = tool.execute(agent_id="test", duration_s=0)
    assert not r1.success
    r2 = tool.execute(agent_id="test", duration_s=99999)
    assert not r2.success


def test_sleep_publishes_event(tmp_path, monkeypatch):
    """agent_sleep 正常调用 → AGENT_SLEEP 落 bus + WAITING。"""
    from src.events.sqlite_bus import SQLiteEventBus
    from src.agent.registry import AgentRegistry
    from src.agent.models import AgentStatus

    bus = SQLiteEventBus(tmp_path / "bus.db")
    registry = AgentRegistry(db_path=tmp_path / "reg.db",
                             checkpoint_root=tmp_path / "ckpt")
    registry.register_core("main", "主协调", manager_id="main")
    worker = registry.spawn_worker("research", "研究员", manager_id="main")
    worker_id = worker.id  # 实例 id (research_1), 非模板名

    # stub get_agent_registry / get_event_bus
    # stub: tool 内 import from src.server.api_server, 但 api_server 模块导出的
    #   get_agent_registry / get_event_bus 是模块级函数, stub 在导入源
    monkeypatch.setattr("src.server.api_server.get_agent_registry", lambda: registry)
    monkeypatch.setattr("src.server.api_server.get_event_bus", lambda: bus)

    tool = AgentSleepTool()
    result = tool.execute(agent_id=worker_id, duration_s=30,
                          reason="等待GPU训练完成",
                          check_cmd="nvidia-smi | grep python")

    assert result.success, f"agent_sleep 应成功: {result.error}"
    assert result.output["agent_id"] == worker_id
    assert result.output["duration_s"] == 30
    assert result.output["sleep_event_id"].startswith("evt_")

    # 验证状态 → WAITING
    agent = registry.get(worker_id)
    assert agent.status.value == "waiting", f"状态应为 waiting: {agent.status.value}"
    assert agent.wake_at is not None

    # 验证 AGENT_SLEEP 事件落 bus (用 list_events — consume 会 gate 未来 wake_at 事件)
    events = bus.list_events(limit=10)
    assert any(e.type == "AGENT_SLEEP" and e.source == worker_id for e in events)
