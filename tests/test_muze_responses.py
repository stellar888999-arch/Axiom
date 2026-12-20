import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from src.agent.api_loop import ApiLoopEngine, resolve_model
from src.agent.planner import build_planner
from src.model_adapter.base import ModelMessage
from src.tools.providers import ProviderConfig, ProviderRegistry


def test_pro_planner_and_tool_loop_use_muze_responses(monkeypatch):
    requests = []
    outputs = [
        [{"type": "message", "content": [
            {"type": "output_text", "text": '[{"desc": "plan via Muze"}]'}
        ]}],
        [{"type": "function_call", "call_id": "call_123", "name": "inspect",
          "arguments": '{"name": "task"}'}],
        [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            index = len(requests)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = []
            if index == 2:
                events.append({"type": "response.output_text.delta", "delta": "done"})
            events.append({"type": "response.completed", "response": {
                "status": "completed", "model": "gpt-6.1-sol", "output": outputs[index],
                "usage": {"input_tokens": 20, "output_tokens": 8,
                          "input_tokens_details": {"cached_tokens": 4}},
            }})
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        provider = ProviderConfig("muze", "openai_responses",
                                  base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                  api_key="test-muze-key")
        monkeypatch.setattr(ProviderRegistry, "resolve", lambda name: provider)
        try:
            assert build_planner()("plan this")[0]["desc"] == "plan via Muze"
            engine = ApiLoopEngine()
            messages = [ModelMessage("user", "inspect task")]
            tools = [{"name": "inspect", "description": "Read state",
                      "parameters": {"type": "object"}}]
            first = engine.complete(messages, tools=tools, model=resolve_model("pro"))
            assert first.tool_calls[0]["arguments"] == {"name": "task"}
            messages += [
                ModelMessage("assistant", "", tool_calls=first.tool_calls),
                ModelMessage("tool", "ready", tool_call_id="call_123"),
            ]
            chunks = []
            result = engine.complete(messages, tools=tools, model=resolve_model("pro"),
                                     on_chunk=chunks.append)
            assert result.content == "done"
            assert chunks == ["done"]
            assert result.usage == {
                "prompt_tokens": 20, "completion_tokens": 8,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {},
            }
        finally:
            server.shutdown()
            thread.join()

    assert len(requests) == 3
    assert all(path == "/v1/responses" and auth == "Bearer test-muze-key"
               and body["model"] == "gpt-6.1-sol" for path, auth, body in requests)
    assert requests[1][2]["tools"][0]["name"] == "inspect"
    assert requests[2][2]["input"][-2]["call_id"] == "call_123"
    assert requests[2][2]["input"][-1] == {
        "type": "function_call_output", "call_id": "call_123", "output": "ready",
    }
