"""OpenAI-compatible backend tests against a fake server (no network, no GPU)."""
import json
from types import SimpleNamespace as NS

from scomicsagent import OpenAICompatLLM, ToolAgent, Workspace, make_llm, registry
from scomicsagent.llm import AnthropicLLM, parse_text_tool_calls, to_openai_messages


class FakeOpenAI:
    """Mimics client.chat.completions.create; replays queued messages and records requests."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        msg = self.replies.pop(0)
        return NS(choices=[NS(message=msg, finish_reason="stop")],
                  usage=NS(prompt_tokens=100, completion_tokens=20))


def call(name, args, i="c1", as_string=True):
    return NS(id=i, type="function",
              function=NS(name=name, arguments=json.dumps(args) if as_string else args))


def test_native_tool_calls_drive_agent_loop(tmp_path, h5ad_path):
    fake = FakeOpenAI([
        NS(content=None, tool_calls=[call("load_data", {"path": h5ad_path})]),
        NS(content=None, tool_calls=[call("qc_summary", {"mito_prefix": "MT-"}, "c2")]),
        NS(content="Loaded and QC'd.", tool_calls=None),
    ])
    llm = OpenAICompatLLM("Qwen/Qwen3.8-27B", client=fake)
    res = ToolAgent("executor", llm, "sys", registry, max_steps=5).run("go", Workspace(out_dir=tmp_path))
    assert res.final_text == "Loaded and QC'd." and res.tool_calls == 2
    req = fake.requests[2]
    assert req["tools"][0]["type"] == "function" and req["messages"][0]["role"] == "system"
    roles = [m["role"] for m in req["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert req["messages"][2]["tool_calls"][0]["function"]["name"] == "load_data"
    assert json.loads(req["messages"][3]["content"])["n_cells"] == 1060


def test_recovers_xml_tool_calls_left_in_text():
    text = ("Clustering now.\n<tool_call>\n<function=cluster>\n<parameter=resolution>\n0.4\n"
            "</parameter>\n</function>\n</tool_call>")
    fake = FakeOpenAI([NS(content=text, tool_calls=None)])
    r = OpenAICompatLLM("q", client=fake)("sys", [{"role": "user", "content": "x"}], registry.specs())
    assert r.text == "Clustering now."
    assert r.tool_calls[0].name == "cluster" and r.tool_calls[0].input == {"resolution": 0.4}


def test_recovers_hermes_json_tool_calls_and_bad_arguments():
    txt, calls = parse_text_tool_calls('<tool_call>{"name": "embed", "arguments": {"n_pcs": 20}}</tool_call>')
    assert calls[0].name == "embed" and calls[0].input == {"n_pcs": 20} and txt == ""
    fake = FakeOpenAI([NS(content=None, tool_calls=[call("embed", "{n_pcs: 20", as_string=False)])])
    r = OpenAICompatLLM("q", client=fake)("s", [{"role": "user", "content": "x"}], registry.specs())
    assert "__unparsed_arguments__" in r.tool_calls[0].input  # becomes a ToolError the model sees


def test_message_translation_keeps_text_and_results():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                              {"type": "tool_use", "id": "t1", "name": "inspect_state", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}", "is_error": False}]}]
    out = to_openai_messages("S", msgs)
    assert out[2]["content"] == "ok" and out[3] == {"role": "tool", "tool_call_id": "t1", "content": "{}"}


def test_make_llm_specs(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert isinstance(make_llm("claude"), AnthropicLLM)
    assert make_llm("claude-opus").model == "claude-opus-5-5"
    q = make_llm("qwen")
    assert isinstance(q, OpenAICompatLLM) and q.model == "Qwen/Qwen3.8-27B"
    assert str(q.client.base_url).startswith("http://localhost:8000")
    o = make_llm("ollama:some-model")
    assert str(o.client.base_url).startswith("http://localhost:11434")
    c = make_llm("vllm:Qwen/Qwen3.8-27B", base_url="http://gpu-node:9000/v1")
    assert "gpu-node:9000" in str(c.client.base_url)
