"""
M8 上下文压缩测试 (2026-08-06) — test_compact。
验证 compact_context 的核心行为: 摘要生成 / 失败降级 / 短消息跳过。
"""
from __future__ import annotations

import pytest


# ── Fake service ─────────────────────────────────────────

class FakeCompactService:
    """模拟 DeepSeekService — 可预设返回的摘要。"""
    def __init__(self, summary: str | None = None, raise_on_complete: bool = False):
        self.summary = summary or (
            "This is a valid compact summary of the conversation with key decisions "
            "and progress. The agent completed task X and is waiting for next instructions. "
            "Important files: src/main.py, config/settings.yaml. Current state: idle."
        )
        self.raise_on_complete = raise_on_complete
        self.last_messages: list = []
        self.call_count = 0

    def complete(self, messages, max_tokens=2000, temperature=0.3, tools=None):
        self.last_messages = messages
        self.last_tools = tools
        self.call_count += 1
        if self.raise_on_complete:
            raise RuntimeError("API 不可用")
        # 模拟 DeepSeek ModelResponse
        return _FakeResponse(self.summary)


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


# ── 消息构建辅助 ─────────────────────────────────────────

def _make_msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _long_history(n: int = 20) -> list[dict]:
    """构建 n 条对话历史（>=10 才触发压缩）。"""
    msgs = [{"role": "system", "content": "You are a helpful agent."}]
    for i in range(n):
        msgs.append({"role": "user", "content": f"Message {i}: " + "lorem ipsum " * 20})
        msgs.append({"role": "assistant", "content": f"Reply {i}: " + "dolor sit amet " * 20})
    return msgs


# ── 测试 ─────────────────────────────────────────────────

class TestCompactContext:
    """compact_context 核心逻辑。"""

    def test_skips_short_history(self):
        """少于 10 条消息 → 不压缩，返回 None。"""
        from src.agent.compact import compact_context

        svc = FakeCompactService()
        result = compact_context(svc, [_make_msg("user", "hi")], agent_id="test")
        assert result is None
        assert svc.call_count == 0

    def test_compresses_long_history(self):
        """>=10 条消息 → 调 LLM 生成摘要。"""
        from src.agent.compact import compact_context

        msgs = _long_history(12)
        svc = FakeCompactService(
            "压缩后的摘要: 用户问了关于项目架构的问题, agent 检查了代码库并回答了设计方案。"
            "关键发现包括 src/main.py 需要重构, 配置文件需要更新。下一步是编写单元测试。")
        summary = compact_context(svc, msgs, agent_id="test")

        assert summary is not None
        assert "压缩后的摘要" in summary
        assert svc.call_count == 1

    def test_handles_service_failure(self):
        """LLM 调用失败 → 返回 None (不抛异常, 不阻塞主流程)。"""
        from src.agent.compact import compact_context

        msgs = _long_history(15)
        svc = FakeCompactService(raise_on_complete=True)
        summary = compact_context(svc, msgs, agent_id="test")

        assert summary is None  # 降级返回 None
        assert svc.call_count == 1

    def test_handles_model_response_object(self):
        """ModelResponse 对象 (带 .content 属性) → 正确提取摘要。"""
        from src.agent.compact import compact_context

        msgs = _long_history(12)
        svc = FakeCompactService()
        svc.summary = "Final summary with key findings and important decisions made during the session."
        summary = compact_context(svc, msgs, agent_id="test")

        assert summary == "Final summary with key findings and important decisions made during the session."

    def test_rejects_short_summary(self):
        """摘要太短 (<50 chars) → 返回 None。"""
        from src.agent.compact import compact_context

        msgs = _long_history(12)
        svc = FakeCompactService("short")  # < 50 chars
        summary = compact_context(svc, msgs, agent_id="test")

        assert summary is None

    def test_compact_prompt_includes_head_and_tail(self):
        """compact prompt 包含历史头 + 尾 (头尾兼顾)。"""
        from src.agent.compact import compact_context

        msgs = _long_history(20)
        svc = FakeCompactService()
        compact_context(svc, msgs, agent_id="test")

        # 验证 prompt 包含 system + 用户/assistant 角色
        roles_in_prompt = {m["role"] for m in svc.last_messages}
        assert "system" in roles_in_prompt

    def test_compact_prompt_reuses_prefix_and_appends_instruction(self):
        """ P1 (2026-08-14, harness buildSummarizationInput 模式): 摘要调用 =
        热请求前缀原样 + 尾部 user 压缩指令 — 复用 provider KV 缓存。"""
        from src.agent.compact import compact_context

        msgs = _long_history(12)
        svc = FakeCompactService()
        tools = [{"name": "file_read", "description": "read"}]
        compact_context(svc, msgs, agent_id="test", tools=tools)

        prompt = svc.last_messages
        # 原样透传: 消息条数 = 原消息 + 1 条尾部指令 (不截断不省略)
        assert len(prompt) == len(msgs) + 1
        # 消息内容原样 (与主请求字节一致)
        for i, m in enumerate(msgs):
            assert prompt[i]["role"] == m["role"]
            assert prompt[i]["content"] == m["content"]
        # 最后一条 = user 压缩指令 (不是 system — 不碰前缀头部)
        tail = prompt[-1]
        assert tail["role"] == "user"
        assert "context compressor" in tail["content"]
        # tools 原样传给摘要调用 (不省略防尾部错位)
        assert svc.last_tools == tools


class TestMsgHelpers:
    """_msg_role / _msg_content 兼容 dict 和 dataclass。"""

    def test_dict_access(self):
        from src.agent.compact import _msg_role, _msg_content

        m = {"role": "user", "content": "hello"}
        assert _msg_role(m) == "user"
        assert _msg_content(m) == "hello"

    def test_dataclass_access(self):
        from src.agent.compact import _msg_role, _msg_content
        from dataclasses import dataclass

        @dataclass
        class ModelMessage:
            role: str = "assistant"
            content: str = "world"

        m = ModelMessage()
        assert _msg_role(m) == "assistant"
        assert _msg_content(m) == "world"

    def test_missing_role_defaults_user(self):
        from src.agent.compact import _msg_role

        class NoRole:
            pass

        assert _msg_role(NoRole()) == "user"
        assert _msg_role({}) == "user"


class TestCompactIfNeeded:
    """P0-2 (2026-08-14): compact_if_needed 组装 — 摘要 user 化 + P0-1 快照保留。"""

    def _make_engine(self, summary: str | None = None):
        from src.agent.api_loop import ApiLoopEngine

        svc = FakeCompactService(summary=summary)
        engine = ApiLoopEngine(service=svc, model="deepseek-v4-flash",
                               context_limit=1_000_000)
        engine.compression_due = True
        return engine, svc

    @staticmethod
    def _make_ctx(n_rounds: int = 6) -> list[dict]:
        """P0-1 后的真实消息布局: system(角色+模型) + user(目录) + user(项目) + 输入 + 工具轮。"""
        msgs = [
            {"role": "system", "content": "You are a coordinator agent."},
            {"role": "system", "content": "[模型] deepseek-v4-pro (实例锁定)"},
            {"role": "user",
             "content": "[Agent 目录] (39 d 存在性快照, 可能过时):\n- main_7 (main, pro, 项目:DemoArm, 归属:main_7)"},
            {"role": "user",
             "content": "[项目] D:\\proj\\DemoArm (本项目专属实例, 只处理本项目事务)"},
            {"role": "user", "content": "[用户消息] 请完成任务"},
        ]
        for i in range(n_rounds):
            msgs.append({"role": "assistant", "content": f"tool call {i}",
                         "tool_calls": [{"id": f"c{i}", "name": "file_read",
                                         "arguments": "{}"}]})
            msgs.append({"role": "tool", "content": f"result {i}",
                         "tool_call_id": f"c{i}"})
        return msgs

    def test_summary_becomes_user_and_snapshot_kept(self):
        """P0-2: 摘要改 user checkpoint 帧 + P0-1 快照 (目录/项目) 压缩后不丢失。"""
        engine, _ = self._make_engine()
        new = engine.compact_if_needed(self._make_ctx(), agent_id="main_7")
        assert new is not None
        roles = [m["role"] for m in new]
        # system 段只剩 2 条 (角色 + [模型]), 摘要不再进 system
        assert roles.count("system") == 2
        summary_msgs = [m for m in new if "## Context Summary" in m["content"]]
        assert len(summary_msgs) == 1
        assert summary_msgs[0]["role"] == "user"
        # P0-1 快照保留且不重复
        contents = [m["content"] for m in new]
        dir_c = [c for c in contents if c.startswith("[Agent 目录]")]
        proj_c = [c for c in contents if c.startswith("[项目]")]
        assert len(dir_c) == 1 and len(proj_c) == 1
        # 顺序: system → 目录 → 项目 → 摘要 → 最近轮次
        idx_dir = contents.index(dir_c[0])
        idx_proj = contents.index(proj_c[0])
        idx_sum = next(i for i, m in enumerate(new) if "## Context Summary" in m["content"])
        assert idx_dir < idx_proj < idx_sum
        tail = new[idx_sum + 1:]
        assert len(tail) == 10  # 最近 10 条非快照轮次
        assert tail[0]["role"] == "assistant"

    def test_system_prefix_unchanged_after_compact(self):
        """P0-2 核心: 压缩后 system 段字节不变 → 前缀缓存不失效。"""
        engine, _ = self._make_engine()
        msgs = self._make_ctx()
        new = engine.compact_if_needed(msgs, agent_id="main_7")
        sys_before = [m["content"] for m in msgs if m["role"] == "system"]
        sys_after = [m["content"] for m in new if m["role"] == "system"]
        assert sys_before == sys_after

    def test_not_due_returns_none(self):
        """未触发 compression_due → 不压缩。"""
        from src.agent.api_loop import ApiLoopEngine

        svc = FakeCompactService()
        engine = ApiLoopEngine(service=svc, model="deepseek-v4-flash",
                               context_limit=1_000_000)
        assert engine.compact_if_needed(self._make_ctx(), agent_id="main_7") is None
