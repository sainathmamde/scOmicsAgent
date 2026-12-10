"""scAgent: a multi-agent, tool-using LLM system for single-cell RNA-seq analysis."""
import warnings as _w

for _cat in (FutureWarning, DeprecationWarning):
    _w.filterwarnings("ignore", category=_cat)
_w.filterwarnings("ignore", message=".*zero-centering a sparse.*")
_w.filterwarnings("ignore", message=".*Moving element from .uns.*")


def _patch_sparse_getnnz():
    """Older scanpy calls .getnnz(axis=...) on sparse matrices; newer scipy sparse *arrays*
    (csr_array, csc_array) dropped it. Add a minimal equivalent so either combination works."""
    import numpy as _np
    import scipy.sparse as _sp

    def getnnz(self, axis=None):
        if axis is None:
            return self.nnz
        m = self.tocsr() if axis in (1, -1) else self.tocsc()
        return _np.diff(m.indptr)

    for cls in ("csr_array", "csc_array", "coo_array"):
        c = getattr(_sp, cls, None)
        if c is not None and not hasattr(c, "getnnz"):
            c.getnnz = getnnz


_patch_sparse_getnnz()
from .agent import AgentResult, ToolAgent, Tracer, extract_json
from .evaluate import (EvalCase, rescore, rescore_repeats, run_benchmark, run_repeats, score,
                       trace_cost)
from .llm import AnthropicLLM, LLMResponse, OpenAICompatLLM, ScriptedLLM, ToolCall, make_llm
from .orchestrator import Orchestrator, RunResult
from .tools import ToolError, ToolRegistry, Workspace, registry
from . import senescence  # noqa: F401  (registers sen_* tools)
from . import annotation  # noqa: F401  (registers extra annotation tools)

__version__ = "0.1.0"
