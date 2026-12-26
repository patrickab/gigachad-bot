"""src/heavy_jobs/research.py as the process the app starts, with a stand-in for the GPT-Researcher library."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

RESEARCH = Path(__file__).resolve().parents[1] / "src/heavy_jobs/research.py"
STAND_IN = """
import json
from pathlib import Path

class GPTResearcher:
    def __init__(self, query, report_type, config_path):
        self.query, self.report_type = query, report_type
        self.config = json.loads(Path(config_path).read_text())

    async def conduct_research(self):
        print("researching")
        if self.query == "broken":
            raise RuntimeError("no model answered")

    async def write_report(self):
        return f"{self.report_type} on {self.query} by {self.config['FAST_LLM']}" if self.query != "empty" else None

    def get_source_urls(self):
        return ["https://scraped", "https://both"]

    def get_research_sources(self):
        return [{"url": "https://both"}, {"title": "no url"}, {"url": "https://snippet"}]

    def get_costs(self):
        return 0.5
"""


@pytest.fixture
def result_file(tmp_path: Path) -> Path:
    return tmp_path / "result.json"


def run_research(result_file: Path, query: str) -> subprocess.CompletedProcess[str]:
    libraries = result_file.parent / "libraries"
    libraries.mkdir()
    (libraries / "gpt_researcher.py").write_text(STAND_IN)
    request = {"query": query, "report_type": "deep", "config": {"FAST_LLM": "small"}}
    return subprocess.run(
        [sys.executable, str(RESEARCH), str(result_file)],
        input=json.dumps(request),
        env={**os.environ, "PYTHONPATH": str(libraries)},
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize(("query", "report"), [("tides", "deep on tides by small"), ("empty", "")])
def test_a_run_writes_its_report_sources_and_costs(result_file: Path, query: str, report: str):
    done = run_research(result_file, query)

    assert done.returncode == 0, done.stderr
    assert json.loads(result_file.read_text()) == {
        "report": report,
        "sources": ["https://scraped", "https://both", "https://snippet"],
        "costs": 0.5,
    }


def test_a_failed_run_ends_with_an_error_and_no_result(result_file: Path):
    done = run_research(result_file, "broken")

    assert done.returncode != 0
    assert "no model answered" in done.stderr
    assert not result_file.exists()
