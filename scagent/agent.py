"""The tool-use loop and the tracer.

`ToolAgent` is a ReAct-style loop: call the LLM with tool specs, execute every
tool call it makes, feed results (or errors) back, and repeat until the model
stops calling tools or a step budget runs out. Tool errors go back to the
model as `is_error` results, so it can fix its own arguments instead of
crashing the run.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLMResponse
from .tools import ToolError, ToolRegistry, Workspace

MAX_RESULT_CHARS = 6000


class Tracer:
    """Append-only JSONL log of every LLM call and tool call, plus token totals."""

    def __init__(self, path: str | Path | None = None, verbose: bool = True):
        self.path = Path(path) if path else None
        self.verbose = verbose
        self.events: list[dict] = []
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, agent: str, kind: str, **data):
        ev = {"t": round(time.time(), 3), "agent": agent, "kind": kind, **data}
        self.events.append(ev)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(ev, default=str) + "\n")
        if self.verbose:
            if kind == "tool_call":
                print(f"[{agent}] -> {data['name']}({json.dumps(data['input'])[:120]})")
            elif kind == "tool_result":
                tag = "ERROR" if data.get("is_error") else "ok"
                print(f"[{agent}] <- {data['name']} {tag}: {str(data['result'])[:160]}")
            elif kind == "message":
                print(f"[{agent}] {data['text'][:300]}")

    def usage(self, agent: str, resp: LLMResponse):
        cr, cw = getattr(resp, "cache_read_tokens", 0), getattr(resp, "cache_write_tokens", 0)
        self.tokens["input"] += resp.input_tokens
        self.tokens["output"] += resp.output_tokens
        self.tokens["cache_read"] += cr
        self.tokens["cache_write"] += cw
        self.log(agent, "usage", input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                 cache_read_tokens=cr, cache_write_tokens=cw)


@dataclass
class AgentResult:
    final_text: str
    steps: int
    tool_calls: int
    hit_step_limit: bool
    messages: list[dict] = field(default_factory=list)


class ToolAgent:
    def __init__(self, name: str, llm, system: str, registry: ToolRegistry | None = None,
                 tool_names: list[str] | None = None, max_steps: int = 25,
                 tracer: Tracer | None = None):
        self.name = name
        self.llm = llm
        self.system = system
        self.registry = registry
        self.tool_names = tool_names
        self.max_steps = max_steps
        self.tracer = tracer or Tracer(verbose=False)

    def run(self, task: str, ws: Workspace | None = None) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": task}]
        tools = self.registry.specs(self.tool_names) if self.registry else None
        n_calls = 0
        for step in range(1, self.max_steps + 1):
            resp = self.llm(self.system, messages, tools)
            self.tracer.usage(self.name, resp)
            if resp.text:
                self.tracer.log(self.name, "message", text=resp.text, step=step)
            messages.append({"role": "assistant", "content": resp.raw_content or resp.text})
            if not resp.tool_calls:
                return AgentResult(resp.text, step, n_calls, False, messages)

            results = []
            for call in resp.tool_calls:
                n_calls += 1
                self.tracer.log(self.name, "tool_call", name=call.name, input=call.input, step=step)
                try:
                    if self.registry is None or ws is None:
                        raise ToolError("This agent has no tools.")
                    if self.tool_names is not None and call.name not in self.tool_names:
                        raise ToolError(f"Tool '{call.name}' is not available to {self.name}.")
                    out, is_err = json.dumps(self.registry.call(call.name, call.input, ws)), False
                except ToolError as e:
                    out, is_err = f"ToolError: {e}", True
                except Exception as e:  # surface unexpected failures to the model, not the user
                    out, is_err = f"{type(e).__name__}: {e}", True
                if len(out) > MAX_RESULT_CHARS:
                    out = out[:MAX_RESULT_CHARS] + "... [truncated]"
                self.tracer.log(self.name, "tool_result", name=call.name, result=out,
                                is_error=is_err, step=step)
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": out, "is_error": is_err})
            messages.append({"role": "user", "content": results})

        msg = f"Stopped after {self.max_steps} steps without finishing."
        self.tracer.log(self.name, "message", text=msg)
        return AgentResult(msg, self.max_steps, n_calls, True, messages)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    s = text.strip()
    if "```" in s:
        for chunk in s.split("```"):
            chunk = chunk.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                s = chunk
                break
    start, depth = s.find("{"), 0
    if start < 0:
        raise ValueError(f"No JSON object in: {text[:200]}")
    for i in range(start, len(s)):
        depth += {"{": 1, "}": -1}.get(s[i], 0)
        if depth == 0:
            return json.loads(s[start:i + 1])
    raise ValueError(f"Unbalanced JSON in: {text[:200]}")
