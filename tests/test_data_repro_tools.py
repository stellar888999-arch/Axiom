"""数据可复现性工具测试 (30) — data_register / checkpoint (2026-08-13 补齐)。



"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.tools.base import CheckpointTool, DataRegisterTool, ToolRegistry


def test_tools_registered():
    names = [s["name"] for s in ToolRegistry.get_schemas_sorted()]
    assert "data_register" in names
    assert "checkpoint" in names


class TestDataRegister:
    def test_register_and_checksum_deterministic(self, tmp_path: Path):
        d = tmp_path / "ds"
        d.mkdir()
        (d / "a.bin").write_bytes(b"data1")
        (d / "b.bin").write_bytes(b"data2")
        r = DataRegisterTool().execute(name="test_ds", path=str(d), state_dir=tmp_path)
        assert r.success, r.error
        out = r.output
        assert out.get("checksum")
        assert out.get("version", "").startswith("v0.")
        # 同目录再登记 → 相同 checksum (确定性)
        r2 = DataRegisterTool().execute(name="test_ds", path=str(d), state_dir=tmp_path)
        assert r2.success
        assert r2.output["checksum"] == out["checksum"]

    def test_missing_args(self):
        r = DataRegisterTool().execute(name="", path="")
        assert not r.success
        r2 = DataRegisterTool().execute(name="x", path="/no/such/path")
        assert not r2.success
        assert "不存在" in str(r2.error)

    def test_explicit_version(self, tmp_path: Path):
        d = tmp_path / "ds"
        d.mkdir()
        (d / "a").write_bytes(b"x")
        r = DataRegisterTool().execute(name="ds", path=str(d), version="v1.0.0",
                                       state_dir=tmp_path)
        assert r.success
        assert r.output["version"] == "v1.0.0"


class TestCheckpoint:
    def test_save_restore_fresh(self, tmp_path: Path):
        ck = str(tmp_path / "ckpt.pth")
        s = CheckpointTool().execute(action="save", path=ck, experiment_id="e1",
                                     state_dir=tmp_path)
        assert s.success, s.error
        assert s.output.get("fingerprint")
        r = CheckpointTool().execute(action="restore", path=ck, state_dir=tmp_path)
        assert r.success
        # 同环境 restore → 不 stale
        assert r.output.get("stale") is False

    def test_restore_unregistered(self, tmp_path: Path):
        r = CheckpointTool().execute(action="restore",
                                     path=str(tmp_path / "unknown.pth"), state_dir=tmp_path)
        assert not r.success
        assert "未登记" in str(r.error)

    def test_bad_action(self):
        r = CheckpointTool().execute(action="nope")
        assert not r.success

    def test_list_filters_experiment(self, tmp_path: Path):
        CheckpointTool().execute(action="save", path=str(tmp_path / "a.pth"),
                                 experiment_id="e1", state_dir=tmp_path)
        CheckpointTool().execute(action="save", path=str(tmp_path / "b.pth"),
                                 experiment_id="e2", state_dir=tmp_path)
        rows = CheckpointTool().execute(action="list", experiment_id="e1",
                                        state_dir=tmp_path).output["checkpoints"]
        assert all(x.get("experiment_id") == "e1" for x in rows)
        all_rows = CheckpointTool().execute(action="list", state_dir=tmp_path).output["checkpoints"]
        assert len(all_rows) >= 2
