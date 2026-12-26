"""Run GPT-Researcher once: `research.py <result file>`.

- Standard input: `{"query": str, "report_type": str, "config": object}`, `config` being GPT-Researcher's configuration
- The caller sets the environment GPT-Researcher reads (`VLLM_OPENAI_API_BASE`, `OLLAMA_BASE_URL`, ...)
- Success: exit 0 and the result file holds `{"report": str, "sources": [str], "costs": float}`
- Failure: another exit code, the traceback on standard error and no result file
- Runs in this folder's own environment (`pyproject.toml`): imports neither `lib`, `backend` nor `config`
"""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
from typing import TypedDict

from gpt_researcher import GPTResearcher


class ResearchResult(TypedDict):
    report: str
    sources: list[str]
    costs: float


def collect_sources(researcher: GPTResearcher) -> list[str]:
    """List the URLs the report rests on, without duplicates.

    Scraped pages are the source urls. A search hit with a snippet over 100 characters is used as it came (DuckDuckGo's
    usually are) and lands only in the research sources.
    """
    scraped_pages = researcher.get_source_urls()
    search_hits = [source.get("url") for source in researcher.get_research_sources()]
    return list(dict.fromkeys(url for url in [*scraped_pages, *search_hits] if url))


async def run_research(query: str, report_type: str, config: dict[str, object]) -> ResearchResult:
    # GPT-Researcher reads its config from a file path.
    with tempfile.TemporaryDirectory(prefix="gpt-researcher-") as config_dir:
        config_path = Path(config_dir) / "config.json"
        config_path.write_text(json.dumps(config))
        researcher = GPTResearcher(query=query, report_type=report_type, config_path=str(config_path))
        await researcher.conduct_research()
        report = await researcher.write_report()
    return {"report": report or "", "sources": collect_sources(researcher), "costs": researcher.get_costs()}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: research.py <result file>, the request as JSON on standard input")
    request = json.load(sys.stdin)
    result = asyncio.run(run_research(request["query"], request["report_type"], request["config"]))
    Path(sys.argv[1]).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
