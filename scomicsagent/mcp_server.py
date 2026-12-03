"""MCP server exposing scOmicsAgent's analysis tools to any MCP client.

Run:  python -m scomicsagent.mcp_server            (stdio transport)
Client config (e.g. Claude Desktop / Claude Code):
  {"mcpServers": {"scomicsagent": {"command": "python", "args": ["-m", "scomicsagent.mcp_server"]}}}

All tools share one in-memory Workspace per server process, so a client can call load_data,
then qc_filter_mad, ..., annotate, quality_report in sequence, exactly as the executor agent
does. Tool schemas, argument checks, prerequisites and invariants are the same as inside the
agent loop; errors come back as tool errors the client's model can read and fix. Two extra
tools are added: reset_workspace and reward (the ground-truth-free reward for the current state).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .tools import ToolError, Workspace, registry

_EXTRA = [
    {"name": "reset_workspace",
     "description": "Discard the loaded dataset and all progress; optionally set the output directory "
                    "and the allowed cell-type labels for the next analysis.",
     "input_schema": {"type": "object", "properties": {
         "out_dir": {"type": "string", "description": "Where plots and outputs are written"},
         "allowed_labels": {"type": "array", "items": {"type": "string"},
                            "description": "Cell-type names annotations must use (optional)"}}, "required": []}},
    {"name": "reward",
     "description": "Ground-truth-free reward for the current result: marker support, cluster stability, "
                    "resolved share, batch mixing, with gates (labels present, allowed vocabulary, retention).",
     "input_schema": {"type": "object", "properties": {
         "batch_key": {"type": "string", "description": "obs column for batch mixing (optional)"}}, "required": []}},
]


class ToolHost:
    """Transport-independent core: list tools and call them against one Workspace."""

    def __init__(self, out_dir: str | Path = "scomicsagent_mcp_out"):
        self.ws = Workspace(out_dir=Path(out_dir))

    def list_tools(self) -> list[dict]:
        return registry.specs() + _EXTRA

    def call(self, name: str, args: dict | None) -> tuple[str, bool]:
        args = args or {}
        try:
            if name == "reset_workspace":
                self.ws = Workspace(out_dir=Path(args.get("out_dir") or self.ws.out_dir),
                                    allowed_labels=list(args.get("allowed_labels") or []))
                return json.dumps({"reset": True, "out_dir": str(self.ws.out_dir),
                                   "allowed_labels": self.ws.allowed_labels}), False
            if name == "reward":
                from .reward import compute_reward
                if self.ws.adata is None:
                    raise ToolError("No dataset loaded.")
                a = self.ws.adata
                panel = json.loads(a.uns["annotate_panel"]) if "annotate_panel" in a.uns else None
                return json.dumps(compute_reward(a, panel, self.ws.allowed_labels or None,
                                                 a.uns.get("n_cells_loaded"), args.get("batch_key") or None),
                                  default=str), False
            return json.dumps(registry.call(name, args, self.ws), default=str), False
        except ToolError as e:
            return f"ToolError: {e}", True
        except Exception as e:  # surface unexpected failures to the client model
            return f"{type(e).__name__}: {e}", True


def build_server(host: ToolHost | None = None):
    import mcp.types as types
    from mcp.server.lowlevel import Server

    host = host or ToolHost(os.environ.get("SCOMICSAGENT_MCP_OUT", "scomicsagent_mcp_out"))

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(name=t["name"], description=t["description"], input_schema=t["input_schema"])
            for t in host.list_tools()])

    async def on_call_tool(ctx, params):
        text, is_err = host.call(params.name, dict(params.arguments or {}))
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=is_err)

    return Server("scomicsagent", version="0.2.0",
                  instructions="Single-cell analysis tools. Start with load_data (raw counts), then QC "
                               "(qc_filter_mad), normalize_hvg, embed, optional integrate, cluster_scan / "
                               "cluster, annotate with a tissue marker panel, and check with quality_report.",
                  on_list_tools=on_list_tools, on_call_tool=on_call_tool), host


def main():
    import anyio
    from mcp.server.stdio import stdio_server

    server, _ = build_server()

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    main()
