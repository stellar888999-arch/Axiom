"""
Agent 模型覆盖 (2026-08-10, 用户拍板"每个 agent 对应的模型都可以分别切换")

设计: 每个 agent 可覆盖成任意 (provider, model) — 前端 settings 逐 agent 配置。
  - 无覆盖 → 用模板默认档位 (26 路由: main/planner=pro, worker=flash) + 当前激活 provider
  - 有覆盖 → 用指定 provider (ProviderStore) + model (请求链路读)

存储: state/agent_models.json → {"overrides": {agent_id: {provider_id, model_id}}}


  new AgentModelStore(实例级锁不共享) → 两个 POST 并发 read→write 覆盖先写的 (丢失)。
  FileLock(跨进程) 的旁路 .lock 文件用 open("w") 截断, 同进程多线程并发会互相截断锁字节
  → 同进程不可靠。方案: 模块级 RLock(进程内串行) + FileLock(跨进程 daemon 读) 双层。
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from src.paths import PROJECT_ROOT
from src.concurrency.file_lock import FileLock


#   单独 FileLock 同进程会因 open("w") 截断锁失效, 必须先进程内串行。
_store_lock = threading.RLock()


class AgentModelStore:
    def __init__(self, store_path: str | Path | None = None):
        self.path = Path(store_path) if store_path \
            else PROJECT_ROOT / "state" / "agent_models.json"

    @contextmanager
    def _serialized(self):
        """进程内 RLock + 跨进程 FileLock 双层锁 — 读-改-写原子。"""
        with _store_lock:
            with FileLock(self.path):
                yield

    def _read(self) -> dict:
        if not self.path.exists():
            return {"overrides": {}, "upgrades": {}, "vision": {}}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"overrides": {}, "upgrades": {}, "vision": {}}

    def _write(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ── 默认档位 (26 路由) ──

    @staticmethod
    def defaults() -> dict:
        """每个模板的默认模型档位 — 从 AgentTemplate.model_hint + 26 路由合成。


        (26 路由有档位) — 否则前端 agent 模型列表缺子 agent, 无法设置。
        """
        try:
            from src.agent.models import AGENT_TEMPLATES
            d = {t.template_id: t.model_hint for t in AGENT_TEMPLATES.values()}
        except Exception:
            d = {}
        d.setdefault("main", "pro")
        d.setdefault("planner", "pro")
        d.setdefault("memory_manager", "flash")
        d.setdefault("coding", "flash")
        d.setdefault("research", "flash")
        d.setdefault("experiment", "flash")
        d.setdefault("archiver", "flash")
        d.setdefault("sub_research", "flash")
        d.setdefault("reviewer", "flash")
        return d

    @staticmethod
    def default_model_for(template_id: str) -> str:
        """模板默认模型 id (无覆盖时用)。"""
        from src.agent.api_loop import MODEL_HINT_TO_ID, DEFAULT_MODEL
        hint = AgentModelStore.defaults().get(template_id, "")
        return MODEL_HINT_TO_ID.get(hint, DEFAULT_MODEL)

    # ── 覆盖 CRUD ──

    def overrides(self) -> dict:
        with self._serialized():
            return self._read().get("overrides", {})

    def get_override(self, agent_id: str) -> dict | None:
        with self._serialized():
            return self._read().get("overrides", {}).get(agent_id)

    def set_override(self, agent_id: str, provider_id: str, model_id: str) -> dict:

        #   且每请求 new AgentModelStore(实例级锁不共享) → 两个 POST 并发 read→write 覆盖
        #   先写的。改用跨进程 FileLock 包裹读-改-写 (agent_models.json.lock 旁路文件)。
        with self._serialized():
            data = self._read()
            data["overrides"][agent_id] = {"provider_id": provider_id, "model_id": model_id,
                                           "updated_at": datetime.now().isoformat()}
            self._write(data)
            return data["overrides"][agent_id]

    def clear_override(self, agent_id: str) -> bool:
        with self._serialized():
            data = self._read()
            if agent_id in data.get("overrides", {}):
                del data["overrides"][agent_id]
                self._write(data)
                return True
            return False

    # ── 升级模型 (失败/高成本时用的付费升级, CostRouter 消费) ──

    def upgrades(self) -> dict:
        with self._serialized():
            return self._read().get("upgrades", {})

    def set_upgrade(self, agent_id: str, provider_id: str, model_id: str) -> dict:
        with self._serialized():
            data = self._read()
            data.setdefault("upgrades", {})[agent_id] = {"provider_id": provider_id,
                                                         "model_id": model_id}
            self._write(data)
            return data["upgrades"][agent_id]

    def clear_upgrade(self, agent_id: str) -> bool:
        with self._serialized():
            data = self._read()
            if agent_id in data.get("upgrades", {}):
                del data["upgrades"][agent_id]
                self._write(data)
                return True
            return False

    def get_upgrade(self, agent_id: str) -> dict | None:
        with self._serialized():
            return self._read().get("upgrades", {}).get(agent_id)

    # ── 识图模型 (visual_analyze 消费) ──

    def get_vision(self) -> dict:
        with self._serialized():
            v = self._read().get("vision") or {}
            return {"provider_id": v.get("provider_id", ""), "model_id": v.get("model_id", "")}

    def set_vision(self, provider_id: str, model_id: str) -> dict:
        with self._serialized():
            data = self._read()
            data["vision"] = {"provider_id": provider_id, "model_id": model_id}
            self._write(data)
            return data["vision"]

    # ── 请求链路查询: agent 最终用的 (provider_id, model_id) ──

    def resolve_agent_model(self, agent_id: str, template_id: str) -> dict:
        """agent 最终模型配置 — 覆盖优先, 否则默认档位 + 激活 provider。

        返回 {provider_id, model_id, overridden: bool}


          传 agent **实例 id** (main_4) → 曾只按 agent_id 查 → 查不到 → 回退默认档位 +
          激活 provider → 用错 key 调模型 (如 zen key 调 deepseek-v4-pro → 401) →
          前端工作区无回复。agent_id 查不到 → fallback template_id。
        """
        ov = self.get_override(agent_id)
        if ov is None and template_id and template_id != agent_id:
            ov = self.get_override(template_id)
        if ov and ov.get("provider_id") and ov.get("model_id"):
            return {"provider_id": ov["provider_id"], "model_id": ov["model_id"],
                    "overridden": True}
        from src.server.provider_store import ProviderStore
        from src.model_adapter.responses import PRO_MODEL, PRO_PROVIDER
        model = self.default_model_for(template_id)
        if model == PRO_MODEL:
            return {"provider_id": PRO_PROVIDER, "model_id": model, "overridden": False}
        store = ProviderStore()
        active = store.active()
        return {"provider_id": active["id"] if active else "",
                "model_id": model,
                "overridden": False}
