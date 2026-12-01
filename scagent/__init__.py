"""scAgent: a multi-agent, tool-using LLM system for single-cell RNA-seq analysis."""
import warnings as _w

for _cat in (FutureWarning, DeprecationWarning):
    _w.filterwarnings("ignore", category=_cat)
_w.filterwarnings("ignore", message=".*zero-centering a sparse.*")
_w.filterwarnings("ignore", message=".*Moving element from .uns.*")
from .agent import AgentResult, ToolAgent, Tracer, extract_json
from .evaluate import (EvalCase, rescore, rescore_repeats, run_benchmark, run_repeats, score,
                       trace_cost)
from .llm import AnthropicLLM, LLMResponse, OpenAICompatLLM, ScriptedLLM, ToolCall, make_llm
from .orchestrator import Orchestrator, RunResult
from .tools import ToolError, ToolRegistry, Workspace, registry

__version__ = "0.1.0"
