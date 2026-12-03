"""MCP server: a real stdio client lists the tools and runs a full analysis through them."""
import json
import sys

import anyio

from test_core import PANEL


def test_mcp_stdio_end_to_end(tmp_path, h5ad_path):
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-W", "ignore", "-m", "scomicsagent.mcp_server"],
                                   env={"SCOMICSAGENT_MCP_OUT": str(tmp_path / "out"), "PATH": "/usr/bin:/bin"})
    out = {}

    async def run():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                out["names"] = names
                await s.call_tool("reset_workspace", {"allowed_labels": ["T cell", "NK cell", "B cell", "Monocyte"]})
                steps = [("load_data", {"path": h5ad_path}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                         ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                         ("cluster", {"resolution": 0.3}), ("annotate", {"marker_json": PANEL})]
                for name, args in steps:
                    res = await s.call_tool(name, args)
                    assert not res.is_error, (name, res.content[0].text)
                bad = await s.call_tool("cluster", {"resolution": "x", "bogus": 1})
                out["bad"] = (bad.is_error, bad.content[0].text)
                out["quality"] = json.loads((await s.call_tool("quality_report", {})).content[0].text)
                out["reward"] = json.loads((await s.call_tool("reward", {})).content[0].text)

    anyio.run(run)
    assert {"load_data", "qc_filter_mad", "annotate", "quality_report", "reward", "reset_workspace"} <= out["names"]
    assert out["bad"][0] and "Unexpected arguments" in out["bad"][1]
    assert out["quality"]["recommended_verdict"] == "approve"
    assert out["reward"]["reward"] > 0.85 and not out["reward"]["gates_failed"]
