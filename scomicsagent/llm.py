"""LLM backends.

Every backend takes (system, messages, tools) and returns an `LLMResponse` in a
provider-neutral shape, so agents never touch provider-specific objects.
`ScriptedLLM` replays fixed responses, which is how the agent loop is tested
without network access or API cost.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

# one 'HTTP Request: POST ...' line per API call is noise in benchmark logs
logging.getLogger("httpx").setLevel(logging.WARNING)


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
    input_tokens: int = 0            # uncached input
    output_tokens: int = 0
    raw_content: list[dict] = field(default_factory=list)  # assistant turn, replayable
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def with_cache_breakpoints(system: str, messages: list[dict], tools: list[dict] | None):
    """Mark the stable prefix for Anthropic prompt caching.

    Breakpoints: end of the tool list, end of the system prompt, and the last block of the
    latest message. Each agent turn then re-reads everything before the newest message from
    cache instead of paying full input price. Copies are made; the caller's transcript is
    not modified.
    """
    eph = {"type": "ephemeral"}
    sys_blocks = [{"type": "text", "text": system, "cache_control": eph}]
    tools_c = None
    if tools:
        tools_c = [dict(t) for t in tools]
        tools_c[-1] = {**tools_c[-1], "cache_control": eph}
    msgs = [dict(m) for m in messages]
    if msgs:
        last = msgs[-1]
        content = last["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else [dict(b) for b in content]
        if blocks:
            blocks[-1] = {**blocks[-1], "cache_control": eph}
            msgs[-1] = {**last, "content": blocks}
    return sys_blocks, msgs, tools_c


class AnthropicLLM:
    """Claude via the Messages API with native tool use."""

    def __init__(self, model: str | None = None, max_tokens: int = 8192,
                 temperature: float | None = None, max_retries: int = 4, cache: bool = True):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("SCOMICSAGENT_MODEL", os.environ.get("SCAGENT_MODEL", "claude-sonnet-5-5"))
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.cache = cache
        self._anthropic = anthropic

    def __call__(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        if self.cache:
            system, messages, tools = with_cache_breakpoints(system, messages, tools)
        kwargs: dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens,
                                      system=system, messages=messages)
        if self.temperature is not None:  # newer models/SDKs reject temperature; only send if asked
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = tools
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.messages.create(**kwargs)
                break
            except TypeError as e:  # SDK doesn't know an optional argument: drop it and retry
                bad = next((k for k in ("temperature",) if k in kwargs and k in str(e)), None)
                if bad is None:
                    raise
                kwargs.pop(bad)
                continue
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
        u = resp.usage
        return LLMResponse(text="\n".join(text_parts), tool_calls=calls,
                           stop_reason=resp.stop_reason,
                           input_tokens=u.input_tokens, output_tokens=u.output_tokens, raw_content=raw,
                           cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                           cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0)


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


# --------------------------------------------------------------------------- OpenAI-compatible

_TOOLCALL_JSON = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_TOOLCALL_XML = re.compile(r"<function=([\w\-]+)>(.*?)</function>", re.S)
_PARAM_XML = re.compile(r"<parameter=([\w\-]+)>\s*(.*?)\s*</parameter>", re.S)


def _coerce(v: str):
    """XML tool params arrive as strings; turn '0.3' / 'true' / '[...]' back into JSON values."""
    try:
        return json.loads(v)
    except (json.JSONDecodeError, TypeError):
        return v


def parse_text_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Recover tool calls that a server left in the text instead of `tool_calls`.

    Handles the Hermes/Qwen JSON form  <tool_call>{"name":..,"arguments":{..}}</tool_call>
    and the Qwen3.x XML form  <tool_call><function=NAME><parameter=x>v</parameter></function></tool_call>.
    """
    calls: list[ToolCall] = []
    for m in _TOOLCALL_XML.finditer(text):
        args = {k: _coerce(v) for k, v in _PARAM_XML.findall(m.group(2))}
        calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", m.group(1), args))
    if not calls:
        for m in _TOOLCALL_JSON.finditer(text):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = _coerce(args) if args else {}
            calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", obj.get("name", ""), args or {}))
    if calls:
        text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    return text, calls


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Translate scAgent's Anthropic-style transcript into chat-completions messages."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] == "assistant":
            text = "\n".join(b["text"] for b in c if b.get("type") == "text")
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in c if b.get("type") == "tool_use"]
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in c:
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
                elif b.get("type") == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


def to_openai_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


class OpenAICompatLLM:
    """Any OpenAI-compatible chat-completions endpoint with function calling.

    Covers open-weight models served locally (vLLM, SGLang, Ollama, llama.cpp),
    hosted gateways (OpenRouter, Together, Fireworks) and OpenAI itself.
    """

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 max_tokens: int = 4096, temperature: float = 0.0, max_retries: int = 4,
                 extra_body: dict | None = None, client=None):
        if client is None:
            import openai
            client = openai.OpenAI(base_url=base_url, api_key=api_key or "not-needed",
                                   max_retries=max_retries)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body or {}

    def __call__(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        kwargs: dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens,
                                      temperature=self.temperature,
                                      messages=to_openai_messages(system, messages))
        otools = to_openai_tools(tools)
        if otools:
            kwargs["tools"] = otools
            kwargs["tool_choice"] = "auto"
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        text = msg.content or ""
        calls = []
        for tc in msg.tool_calls or []:
            args = tc.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"__unparsed_arguments__": args}  # surfaces as a ToolError the model can fix
            calls.append(ToolCall(tc.id or f"call_{uuid.uuid4().hex[:8]}", tc.function.name, args))
        if not calls and tools and "<tool_call>" in text:
            text, calls = parse_text_tool_calls(text)
        raw = ([{"type": "text", "text": text}] if text else []) + \
              [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
        usage = getattr(resp, "usage", None)
        return LLMResponse(text=text, tool_calls=calls,
                           stop_reason="tool_use" if calls else (choice.finish_reason or "end_turn"),
                           input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                           output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                           raw_content=raw)


# --------------------------------------------------------------------------- factory

PROVIDERS = {
    # provider: (default base_url, env var holding the key)
    "anthropic": (None, "ANTHROPIC_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
    "vllm": ("http://localhost:8000/v1", None),
    "sglang": ("http://localhost:30000/v1", None),
    "ollama": ("http://localhost:11434/v1", None),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
}

PRESETS = {
    "claude": "anthropic:claude-sonnet-5-5",
    "claude-opus": "anthropic:claude-opus-5-5",
    "qwen": "vllm:Qwen/Qwen3.8-27B",
}


def make_llm(spec: str | None = None, base_url: str | None = None, api_key: str | None = None, **kw):
    """Build a backend from 'provider:model', e.g.

        make_llm("anthropic:claude-sonnet-5-5")
        make_llm("vllm:Qwen/Qwen3.8-27B")                       # local vLLM on :8000
        make_llm("vllm:Qwen/Qwen3.8-27B", base_url="http://gpu-node:8000/v1")
        make_llm("openrouter:<model id>")                       # hosted, OPENROUTER_API_KEY
        make_llm("claude") / make_llm("qwen")                   # presets

    A bare model name starting with 'claude' means Anthropic. SCOMICSAGENT_MODEL and
    SCOMICSAGENT_BASE_URL set the defaults (the older SCAGENT_* names also work).
    """
    spec = spec or os.environ.get("SCOMICSAGENT_MODEL", os.environ.get("SCAGENT_MODEL", "claude"))
    spec = PRESETS.get(spec, spec)
    if ":" in spec and spec.split(":", 1)[0] in PROVIDERS:
        provider, model = spec.split(":", 1)
    elif spec.startswith("claude"):
        provider, model = "anthropic", spec
    else:
        provider, model = "openai", spec
    if provider == "anthropic":
        return AnthropicLLM(model=model, **kw)
    default_url, key_env = PROVIDERS[provider]
    url = base_url or os.environ.get("SCOMICSAGENT_BASE_URL") or os.environ.get("SCAGENT_BASE_URL") or default_url
    key = api_key or (os.environ.get(key_env) if key_env else None)
    if key_env and not key and provider != "openai":
        raise RuntimeError(f"{provider} needs {key_env} set")
    return OpenAICompatLLM(model=model, base_url=url, api_key=key, **kw)
