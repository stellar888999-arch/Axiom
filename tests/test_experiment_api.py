"""实验生命周期 API — 38 B4 测试 (start/update_metrics/complete 暴露成 API)

P3 (2026-08-06): 曾 snapshot/restore 生产 memory/experiments.jsonl (进程被杀会残留)。
现注入 tmp_path 隔离 — ExperimentAdapter(base_dir=...) + APIHandler.experiment 类属性替换。
"""
import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.server.api_server import ExperimentAdapter


def test_experiment_adapter_lifecycle(tmp_path):
    """adapter: create → start → update_metrics → complete (隔离在 tmp_path)"""
    adapter = ExperimentAdapter(base_dir=tmp_path)
    entry = adapter.create(name="e2e", project="test", config={"lr": 0.01})
    exp_id = entry["id"]
    assert entry["status"] == "queued"

    started = adapter.start(exp_id)
    assert started["status"] == "running"

    updated = adapter.update_metrics(exp_id, {"loss": 0.3})
    assert updated["metrics"]["loss"] == 0.3

    done = adapter.complete(exp_id, success=True)
    assert done["status"] == "completed"
    assert done["duration_sec"] is not None  # start→complete 记了时长
    # 数据落在 tmp_path, 生产 memory/ 无污染
    assert (tmp_path / "experiments.jsonl").exists()


def test_experiment_lifecycle_http(tmp_path, monkeypatch):
    """HTTP: POST /api/experiment/<id>/start|update_metrics|complete 全通 (隔离 tmp)"""
    from http.server import HTTPServer
    from src.server.api_server import APIHandler

    monkeypatch.setattr(APIHandler, "experiment", ExperimentAdapter(base_dir=tmp_path))
    server = None
    try:
        server = HTTPServer(("127.0.0.1", 0), APIHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"

        # create
        req = _post(f"{base}/api/experiment/create",
                    {"name": "http-e2e", "project": "test", "config": {"lr": 0.1}})
        entry = _json(_http(req))
        exp_id = entry["id"]
        assert entry["status"] == "queued"

        # start
        started = _json(_http(_post(f"{base}/api/experiment/{exp_id}/start", {})))
        assert started["status"] == "running"

        # update_metrics
        updated = _json(_http(_post(f"{base}/api/experiment/{exp_id}/update_metrics",
                                    {"metrics": {"accuracy": 0.9}})))
        assert updated["metrics"]["accuracy"] == 0.9

        # complete
        done = _json(_http(_post(f"{base}/api/experiment/{exp_id}/complete", {"success": True})))
        assert done["status"] == "completed"
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()


def _post(url: str, body: dict):
    import urllib.request
    return urllib.request.Request(url, data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"}, method="POST")


def _http(req):
    import urllib.request
    with urllib.request.urlopen(req) as resp:
        return resp.read().decode("utf-8")


def _json(text: str) -> dict:
    return json.loads(text)
