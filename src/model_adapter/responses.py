"""Responses transport for the MuzeAI Pro model."""

import json
from collections.abc import Callable
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.model_adapter.base import ModelAdapter, ModelMessage, ModelProvider, ModelResponse
from src.tools.providers import ProviderRegistry

PRO_MODEL = "gpt-6.1-sol"
PRO_PROVIDER = "muze"


def pro_available() -> bool:
    provider = ProviderRegistry.resolve(PRO_PROVIDER)
    return bool(provider and provider.resolve_api_key().strip())


class ResponsesAdapter(ModelAdapter):
    provider = ModelProvider.GPT
    model_name = PRO_MODEL

    def __init__(self, *, reasoning_effort: str | None = None):
        self.reasoning_effort = reasoning_effort

    def count_tokens(self, messages: list[ModelMessage]) -> int:
        return max(1, sum(len(str(message.content)) for message in messages) // 4)

    def chat(
        self, messages, tools=None, temperature=0.7, max_tokens=4096,
        *, model=None, on_chunk: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> ModelResponse:
        provider = ProviderRegistry.resolve(PRO_PROVIDER)
        key = provider.resolve_api_key().strip() if provider else ""
        if not key:
            raise RuntimeError("Configure MUZE_API_KEY for the Axiom Pro model.")
        body = {
            "model": model or self.model_name,
            "input": _input_items(messages),
            "store": False,
            "stream": True,
            "max_output_tokens": max_tokens,
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if tools:
            body["tools"] = [
                {"type": "function", "name": tool["name"],
                 "description": tool.get("description", ""),
                 "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
                 "strict": False}
                for tool in (item if isinstance(item, dict) else vars(item) for item in tools)
            ]
        request = Request(
            provider.base_url.rstrip("/") + "/responses",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "Accept": "text/event-stream", "User-Agent": "Axiom/1.0"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=180) as response:
                if response.headers.get_content_type() == "application/json":
                    result = json.load(response)
                    parsed = _parse_response(result)
                    if on_chunk and parsed.content:
                        on_chunk(parsed.content)
                    return parsed
                return _read_stream(response, on_chunk, on_reasoning)
        except HTTPError as exc:
            raise RuntimeError(f"MuzeAI Responses request failed (HTTP {exc.code}).") from None


def _input_items(messages):
    # Session repair/checkpoint can leave a tool call without its result.
    outputs = {message.tool_call_id for message in messages if message.role == "tool"}
    sent_calls = set()
    items = []
    for message in messages:
        if message.role == "tool":
            if message.tool_call_id in sent_calls:
                content = message.content
                items.append({"type": "function_call_output", "call_id": message.tool_call_id,
                              "output": content if isinstance(content, str) else json.dumps(content)})
            continue
        if message.content:
            content = message.content
            if isinstance(content, list):
                content = [
                    {"type": "input_image", "image_url": part["image_url"]["url"], "detail": "auto"}
                    if part["type"] == "image_url" else
                    {"type": "output_text" if message.role == "assistant" else "input_text",
                     "text": part["text"]}
                    for part in content
                ]
            items.append({"role": message.role, "content": content})
        for call in message.tool_calls or []:
            if call["id"] not in outputs:
                continue
            arguments = call.get("arguments", {})
            items.append({"type": "function_call", "call_id": call["id"], "name": call["name"],
                          "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)})
            sent_calls.add(call["id"])
    return items


def _read_stream(response, on_chunk, on_reasoning):
    data = []
    emitted_text = False
    for line in response:
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line and data:
            payload = "\n".join(data)
            data.clear()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            event_type = event.get("type")
            if event_type == "response.output_text.delta" and on_chunk:
                on_chunk(event["delta"])
                emitted_text = True
            elif event_type == "response.reasoning_summary_text.delta" and on_reasoning:
                on_reasoning(event["delta"])
            elif event_type in {"response.completed", "response.incomplete"}:
                result = _parse_response(event["response"])
                if on_chunk and not emitted_text and result.content:
                    on_chunk(result.content)
                return result
            elif event_type in {"error", "response.failed"}:
                raise RuntimeError("MuzeAI returned a failed Responses event.")
    raise RuntimeError("MuzeAI stream ended before a final response.")


def _parse_response(response):
    status = response.get("status")
    if status not in {"completed", "incomplete"}:
        raise RuntimeError(f"MuzeAI returned a response with status {status!r}.")
    texts = []
    calls = []
    for item in response.get("output", []):
        if item["type"] == "message":
            texts.extend(
                part.get("text") or part.get("refusal", "")
                for part in item["content"]
                if part["type"] in {"output_text", "refusal"}
            )
        elif item["type"] == "function_call" and status == "completed":
            calls.append({"id": item["call_id"], "type": "function", "name": item["name"],
                          "arguments": json.loads(item["arguments"])})
    usage = response.get("usage")
    return ModelResponse(
        content="".join(texts), tool_calls=calls or None, model=response.get("model") or PRO_MODEL,
        reasoning_effort=(response.get("reasoning") or {}).get("effort"),
        finish_reason="length" if status == "incomplete" else "tool_calls" if calls else "stop",
        usage={
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "prompt_tokens_details": usage.get("input_tokens_details") or {},
            "completion_tokens_details": usage.get("output_tokens_details") or {},
        } if usage else None,
    )
