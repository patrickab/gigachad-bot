"""Tests of the file search: its ranking, its folder limit and when it walks the roots again."""

import json
import threading

import pytest

from backend.routes import file_roots as file_roots_route
from backend.routes.deps import get_file_roots
from lib.host_files import file_search
from tests.shell import REPOSITORY
from tests.support.file_roots import mounted_roots
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

RANKING_CASES = json.loads((REPOSITORY / "src/frontend/lib/__tests__/fuzzyCases.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _no_listings():
    file_search._listings.clear()
    yield
    file_search._listings.clear()


@pytest.fixture
def roots(tmp_path):
    for path in ("notes/plan.md", "plan/other.txt", "src/deep/planner.py", "src/main.py"):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x", encoding="utf-8")
    return mounted_roots(tmp_path)


def names(roots, query, folder=None, limit=60):
    """Names of the hits, by default in the mounted folder: pytest names its path after the test, which a query could match."""
    return [file["name"] for file in file_search.search_files(roots, query, folder or roots.roots()[0], limit)]


@pytest.mark.parametrize("case", RANKING_CASES, ids=[case["name"] for case in RANKING_CASES])
def test_a_shared_ranking_case(tmp_path, case):
    for path in case["ranked"] + case["refused"]:
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x", encoding="utf-8")

    hits = file_search.search_files(mounted_roots(tmp_path), case["query"], str(tmp_path), 60)

    assert [hit["path"].removeprefix(f"{tmp_path}/") for hit in hits] == case["ranked"]


def test_the_limit_keeps_the_best_hits(roots):
    assert names(roots, "plan", limit=1) == ["plan.md"]
    assert names(roots, "zzz") == []


def test_a_folder_limits_the_search_to_its_files_and_their_path_in_it(roots, tmp_path):
    assert names(roots, "plan", str(tmp_path / "src")) == ["planner.py"]
    assert names(roots, "src", str(tmp_path / "src")) == []


def test_a_listing_is_reused_then_renewed_behind_the_search_then_waited_for(roots, tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(file_search.time, "monotonic", lambda: now[0])
    assert names(roots, "fresh") == []
    (tmp_path / "fresh.md").write_text("x", encoding="utf-8")

    now[0] += file_search._RENEWED_AFTER_S - 1
    assert names(roots, "fresh") == []

    now[0] += 1
    names(roots, "fresh")
    for thread in threading.enumerate():
        if thread.name == "file-search-listing":
            thread.join(10)
    assert names(roots, "fresh") == ["fresh.md"]

    (tmp_path / "fresher.md").write_text("x", encoding="utf-8")
    now[0] += file_search._USABLE_FOR_S
    assert names(roots, "fresher") == ["fresher.md"]


def test_the_route_answers_hits_and_an_empty_query_only_prepares(roots):
    client = route_client(file_roots_route.router, overrides={get_file_roots: roots})
    assert client.get("/api/fileroots/search", params={"query": " "}).json() == {"enabled": True, "files": []}
    assert file_search._listings
    [hit] = client.get("/api/fileroots/search", params={"query": "main", "folder": roots.roots()[0]}).json()["files"]
    assert hit["name"] == "main.py"
