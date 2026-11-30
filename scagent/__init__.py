"""scAgent: a multi-agent, tool-using LLM system for single-cell RNA-seq analysis."""
from .agent import AgentResult, ToolAgent, Tracer, extract_json
from .evaluate import EvalCase, run_benchmark, score
from .llm import AnthropicLLM, LLMResponse, OpenAICompatLLM, ScriptedLLM, ToolCall, make_llm
from .orchestrator import Orchestrator, RunResult
from .tools import ToolError, ToolRegistry, Workspace, registry

__version__ = "0.1.0"
