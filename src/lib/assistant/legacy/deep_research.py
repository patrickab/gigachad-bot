"""Parked: nothing offers or calls this. Kept for a later return of the chat's deep research.

Configure and execute GPT-Researcher runs, its chat models served by genai-host's gateway. As a chat tool it took one `query` (the
research question as a full topic), answered with the report and showed the source urls; its settings were depth 2 (1 to 5),
breadth 4 (1 to 10), reasoning effort, report type `deep` and one model each for fast, smart and strategic work.

Each run is a process of its own in the heavy jobs' environment (`src/heavy_jobs/research.py`).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from config import OLLAMA_BASE_URL
from lib.foundation.heavy_jobs import HeavyJobFailedError, run_heavy_job
from lib.model_access import genai_host, pi_models

log = logging.getLogger(__name__)

# GPT-Researcher prices every report with tiktoken, whose encodings download once into a cache (by default under /tmp,
# gone after a reboot). A failed download costs the whole report: `write_report` swallows the error and returns "".
TIKTOKEN_CACHE = os.environ.get("TIKTOKEN_CACHE_DIR") or str(
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gigachad-bot" / "tiktoken"
)
# The line below a traceback's indented frames.
_RAISED_ERROR = re.compile(r"^Traceback \(most recent call last\):\n(?:[ \t].*\n)+(\S.*)", re.MULTILINE)


async def run_deep_research(
    query: str,
    *,
    fast_model: str,
    smart_model: str,
    strategic_model: str,
    depth: int,
    breadth: int,
    reasoning_effort: str | None,
    report_type: str,
    fallback_model: str,
) -> tuple[str, list[str], float]:
    """Run GPT-Researcher to completion and return (report, source urls, costs)."""
    # GPT-Researcher's `vllm_openai` provider is langchain's ChatOpenAI on `VLLM_OPENAI_API_BASE`/`_KEY`, any
    # OpenAI-compatible server, here genai-host's gateway.
    config: dict[str, Any] = {
        "RETRIEVER": "duckduckgo",
        # The gateway serves no embeddings, they stay on Ollama.
        "EMBEDDING": "ollama:nomic-embed-text",
        "FAST_LLM": f"vllm_openai:{pi_models.gateway_model_id(fast_model or fallback_model)}",
        "SMART_LLM": f"vllm_openai:{pi_models.gateway_model_id(smart_model or fallback_model)}",
        "STRATEGIC_LLM": f"vllm_openai:{pi_models.gateway_model_id(strategic_model or fallback_model)}",
        "DEEP_RESEARCH_DEPTH": depth,
        "DEEP_RESEARCH_BREADTH": breadth,
    }
    # Its own `REASONING_EFFORT` reaches OpenAI o-series names only. `LLM_KWARGS` reach every call that passes them
    # (deep research's plan and learnings calls do not), the gateway clamps the effort per model. `none` means unset.
    if reasoning_effort and reasoning_effort != "none":
        config["LLM_KWARGS"] = {"reasoning_effort": reasoning_effort}
    variables = {
        "VLLM_OPENAI_API_BASE": genai_host.gateway_url(),
        # The gateway-only token: the run reads pages from the open web and needs no more.
        "VLLM_OPENAI_API_KEY": genai_host.gateway_token(),
        "OLLAMA_API_BASE": OLLAMA_BASE_URL,
        "OLLAMA_BASE_URL": OLLAMA_BASE_URL,
        "TIKTOKEN_CACHE_DIR": TIKTOKEN_CACHE,
    }
    with tempfile.TemporaryDirectory(prefix="deep-research-") as folder:
        result = Path(folder) / "result.json"
        request = json.dumps({"query": query, "report_type": report_type, "config": config})
        try:
            await run_heavy_job("research.py", str(result), result=result, standard_input=request, variables=variables)
        except HeavyJobFailedError as failure:
            log.warning("Deep research failed: %s", failure)
            raised_errors = _RAISED_ERROR.findall(failure.output)
            if not raised_errors:
                raise
            raise RuntimeError(raised_errors[-1]) from failure
        research = json.loads(result.read_text())
    return research["report"], research["sources"], research["costs"]
