"""A deep research run: the config and variables its process sees, its result, failure and end."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from lib.assistant.legacy import deep_research
from tests.support.processes import heavy_jobs_libraries_fixture, still_running  # noqa: F401

RUN_ENV = ("VLLM_OPENAI_API_BASE", "VLLM_OPENAI_API_KEY", "OPENAI_API_KEY", "TIKTOKEN_CACHE_DIR")
# Its report is what GPT-Researcher would read: its config and the process's variables.
REPORTS_WHAT_IT_READS = f"""
import json, os
class GPTResearcher:
    def __init__(self, query, report_type, config_path):
        self.config = json.load(open(config_path))
    async def conduct_research(self): pass
    async def write_report(self):
        return json.dumps({{"config": self.config, "env": {{name: os.environ.get(name) for name in {RUN_ENV}}}}})
    def get_source_urls(self): return ["https://example.org/scraped"]
    def get_research_sources(self): return [{{"url": "https://example.org/hit"}}]
    def get_costs(self): return 0.5
"""
FAILS = """
import atexit
atexit.register(print, "closing")
class GPTResearcher:
    def __init__(self, **_): print("researching")
    async def conduct_research(self): raise RuntimeError("no model answered")
"""
# Starts a child as a scraper would, writes both pids and waits.
RUNS_FOREVER = """
import os, subprocess, time
from pathlib import Path
child = subprocess.Popen(["sleep", "60"])
pids = Path(__file__).with_name("pids")
pids.with_suffix(".part").write_text(f"{os.getpid()} {child.pid}")
pids.with_suffix(".part").rename(pids)
time.sleep(60)
"""


@pytest.fixture(autouse=True)
def _gateway(monkeypatch, tmp_path):
    monkeypatch.setenv("GIGACHAD_GENAI_HOST_URL", "http://127.0.0.1:8399")
    (tmp_path / "pi-gateway.token").write_text("gateway-token\n", encoding="utf-8")
    monkeypatch.setenv("PI_GATEWAY_TOKEN_FILE", str(tmp_path / "pi-gateway.token"))
    for name in RUN_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gpt_researcher(heavy_jobs_libraries: Path) -> Path:
    """The module file that stands in for the GPT-Researcher library."""
    return heavy_jobs_libraries / "gpt_researcher.py"


async def _run(reasoning_effort: str | None = None) -> tuple[str, list[str], float]:
    return await deep_research.run_deep_research(
        "query",
        fast_model="litellm_proxy/anthropic/claude-haiku-5-5",
        smart_model="",
        strategic_model="ollama/qwen3:8b",
        depth=1,
        breadth=1,
        reasoning_effort=reasoning_effort,
        report_type="deep",
        fallback_model="gemini/gemini-3.5-flash",
    )


async def test_models_and_effort_go_to_the_gateway_for_the_run_only(gpt_researcher: Path):
    gpt_researcher.write_text(REPORTS_WHAT_IT_READS)

    report, urls, costs = await _run("high")

    assert (urls, costs) == (["https://example.org/scraped", "https://example.org/hit"], 0.5)
    config, env = json.loads(report)["config"], json.loads(report)["env"]
    assert (config["FAST_LLM"], config["SMART_LLM"], config["STRATEGIC_LLM"]) == (
        "vllm_openai:anthropic/claude-haiku-5-5",
        "vllm_openai:google/gemini-3.5-flash",
        "vllm_openai:ollama/qwen3:8b",
    )
    assert config["LLM_KWARGS"] == {"reasoning_effort": "high"}
    assert "REASONING_EFFORT" not in config
    # The gateway-only token, and the user's own `OPENAI_API_KEY` stays untouched.
    assert env == {
        "VLLM_OPENAI_API_BASE": "http://127.0.0.1:8399/v1",
        "VLLM_OPENAI_API_KEY": "gateway-token",
        "OPENAI_API_KEY": None,
        "TIKTOKEN_CACHE_DIR": deep_research.TIKTOKEN_CACHE,
    }
    assert all(name not in os.environ for name in RUN_ENV)


async def test_effort_none_sends_no_effort(gpt_researcher: Path):
    gpt_researcher.write_text(REPORTS_WHAT_IT_READS)

    report, _, _ = await _run("none")

    assert "LLM_KWARGS" not in json.loads(report)["config"]


async def test_a_failed_run_raises_with_its_error(gpt_researcher: Path):
    gpt_researcher.write_text(FAILS)

    with pytest.raises(RuntimeError, match=r"^RuntimeError: no model answered$"):
        await _run()


async def test_cancelling_ends_the_process_and_its_children(gpt_researcher: Path):
    gpt_researcher.write_text(RUNS_FOREVER)
    pids = gpt_researcher.with_name("pids")
    run = asyncio.create_task(_run())
    async with asyncio.timeout(20):
        while not pids.exists():
            await asyncio.sleep(0.02)

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert still_running([int(pid) for pid in pids.read_text().split()], seconds=5) == []
