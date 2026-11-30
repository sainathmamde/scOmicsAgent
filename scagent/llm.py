"""LLM backends.

Every backend takes (system, messages, tools) and returns an `LLMResponse` in a
provider-neutral shape, so agents never touch provider-specific objects.
`ScriptedLLM` replays fixed responses, which is how the agent loop is tested
without network access or API cost.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0
    raw_content: list[dict] = field(default_factory=list)  # assistant turn, replayable


class AnthropicLLM:
    """Claude via the Messages API with native tool use."""

    def __init__(self, model: str | None = None, max_tokens: int = 4096,
                 temperature: float = 0.0, max_retries: int = 4):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("SCAGENT_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self._anthropic = anthropic

    def __call__(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        kwargs: dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens,
                                      temperature=self.temperature, system=system,
                                      messages=messages)
        if tools:
            kwargs["tools"] = tools
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.messages.create(**kwargs)
                break
            except (self._anthropic.RateLimitError, self._anthropic.APIConnectionError,
                    self._anthropic.InternalServerError):
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2
        text_parts, calls, raw = [], [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
                raw.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                calls.append(ToolCall(block.id, block.name, dict(block.input)))
                raw.append({"type": "tool_use", "id": block.id, "name": block.name,
                            "input": dict(block.input)})
        return LLMResponse(text="\n".join(text_parts), tool_calls=calls,
                           stop_reason=resp.stop_reason,
                           input_tokens=resp.usage.input_tokens,
                           output_tokens=resp.usage.output_tokens, raw_content=raw)


class ScriptedLLM:
    """Replays a list of responses (or a function of the conversation) for tests/demos."""

    def __init__(self, script: list[LLMResponse] | Callable[[str, list[dict]], LLMResponse]):
        self.script = script
        self.calls: list[dict] = []

    def __call__(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        self.calls.append({"system": system, "messages": [m for m in messages]})
        if callable(self.script):
            resp = self.script(system, messages)
        else:
            if not self.script:
                raise RuntimeError("ScriptedLLM ran out of responses")
            resp = self.script.pop(0)
        if not resp.raw_content:
            raw = [{"type": "text", "text": resp.text}] if resp.text else []
            raw += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
                    for c in resp.tool_calls]
            resp.raw_content = raw
        return resp
