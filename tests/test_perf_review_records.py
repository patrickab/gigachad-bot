"""The columns of the review tables and what `finding_outcomes` tells of a finding (`perf/review_records.py`)."""

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

import polars as pl
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
import pytest

from perf.factory_records import Table, scan, upsert
from perf.review_records import REVIEW_FINDINGS, REVIEW_TEXTS, WORKSPACE_REVIEWS, WORKSPACE_ROUNDS, finding_outcomes
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.test_perf_factory_export import column_paths, field_paths

REPOSITORY = Path(__file__).resolve().parents[1]
FACTORY_SOURCE = REPOSITORY / "packages/agent-factory/src"
AT = datetime(2025, 1, 2, tzinfo=UTC)


def sample_rows(sample: str, list_name: str) -> list[dict[str, object]]:
    return json.loads((FACTORY_SOURCE / f"{sample}-sample.json").read_text())[list_name]


SAMPLE_ROWS = [
    (WORKSPACE_REVIEWS, sample_rows("figures-export", "workspaceReviews"), {"at"}),
    (REVIEW_FINDINGS, sample_rows("review-findings", "findings"), {"at"}),
    (REVIEW_TEXTS, sample_rows("review-texts", "texts"), set()),
]


@pytest.mark.parametrize(("table", "rows", "common_fields"), SAMPLE_ROWS, ids=lambda case: getattr(case, "name", ""))
def test_every_field_of_the_sample_has_a_column_and_every_column_a_field(
    table: Table, rows: list[dict[str, object]], common_fields: set[str]
) -> None:
    columns = set().union(*(column_paths(dtype, name) for name, dtype in table.schema.items()))
    fields = set().union(*(field_paths(row, "") for row in rows))

    assert {path.removeprefix(".") for path in fields if path} == columns | common_fields


@pytest.fixture(name="records", autouse=True)
def records_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAD_FACTORY_RECORDS_DIR", str(tmp_path / "records"))


def store(table: Table, rows: list[dict[str, object]]) -> None:
    common = {"at": AT, "release": None, "exportedAt": AT}
    upsert(table, pl.DataFrame([row | common for row in rows], schema=table.stored_schema))


def outcomes_by_finding() -> dict[str, dict[str, object]]:
    """Return what was said of each finding, without what the finding itself tells."""
    outcomes = finding_outcomes().drop("review", "at", "severity").collect().to_dicts()
    return {outcome.pop("finding"): outcome for outcome in outcomes}


NOTHING_SAID = {"answer": None, "answerReason": None, "isSettled": None, "mustFix": None, "pointState": None}


def test_a_waves_finding_has_the_last_said_of_it() -> None:
    answers = [{"round": 2, "answer": "rejected", "reason": "Meant so"}, {"round": 3, "answer": "fixed", "reason": "Now so"}]
    settlements = [{"round": 2, "isSettled": False, "reason": "No"}, {"round": 3, "isSettled": True, "reason": "Yes"}]
    said = {"answers": answers, "settlements": settlements, "ruling": {"mustFix": True, "reason": "It breaks"}}
    store(
        REVIEW_FINDINGS,
        [
            {"review": "r", "finding": "said", "severity": "high", **said, "point": {"state": "closed", "why": None}},
            {"review": "r", "finding": "silent", "severity": "high", "answers": [], "settlements": []},
        ],
    )

    assert outcomes_by_finding() == {
        "said": {
            "workspace": None, "answer": "fixed", "answerReason": "Now so", "isSettled": True, "mustFix": True, "pointState": "closed",
        },
        "silent": {"workspace": None, **NOTHING_SAID},
    }


def test_a_workspaces_finding_has_the_last_said_of_it_in_any_round_of_its_workspace() -> None:
    store(WORKSPACE_REVIEWS, [{"id": "review", "workspace": "w"}])
    findings = [{"review": "review", "finding": finding, "answers": [], "settlements": []} for finding in ("said", "silent")]
    store(REVIEW_FINDINGS, findings)
    first_round = {
        "workspace": "w",
        "number": 1,
        "answers": [{"finding": "said", "answer": "rejected", "reason": "Meant so"}],
        "rulings": [{"finding": "said", "mustFix": False, "reason": "Fine"}],
    }
    second_round = {
        "workspace": "w",
        "number": 2,
        "answers": [{"finding": "said", "answer": "fixed", "reason": "Now so"}],
        "settlements": [{"finding": "said", "isSettled": False, "reason": "Not yet"}],
    }
    unended_answer = {"workspace": "w", "number": 3, "settlements": []}
    other_workspace = {"workspace": "x", "number": 4, "rulings": [{"finding": "silent", "mustFix": True, "reason": "No"}]}
    rounds = [second_round, first_round, unended_answer, other_workspace]
    store(WORKSPACE_ROUNDS, [each | {"startedAt": AT + timedelta(hours=each["number"])} for each in rounds])

    assert outcomes_by_finding() == {
        "said": {
            "workspace": "w", "answer": "fixed", "answerReason": "Now so", "isSettled": False, "mustFix": False, "pointState": None,
        },
        "silent": {"workspace": "w", **NOTHING_SAID},
    }


def test_outcomes_without_any_records_are_empty() -> None:
    assert finding_outcomes().collect().is_empty()


@pytest.mark.usefixtures("clean_database")
def test_a_round_answered_by_position_is_read_right(
    postgres_pool: ConnectionPool, database_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outcomes = [{"finding": 2, "is_fixed": True, "note": "Renamed"}, {"finding": 1, "is_fixed": False, "note": "Meant so"}]
    fix = {"summary": "Done", "outcomes": outcomes}
    with postgres_pool.connection() as connection:
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) VALUES ('t', %s)", (create_user(postgres_pool),))
        connection.execute(
            "INSERT INTO workspace_reviews (workspace_id, number, thread_id, ended_at, verdict, findings, fix)"
            " VALUES ('w', 1, 't', now(), 'changes', %s, %s)",
            (Jsonb(["a.py:1 high: x", "a.py:2 high: y"]), Jsonb(fix)),
        )
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    monkeypatch.setenv("AGENT_FACTORY_CLI", str(tmp_path / "no-factory"))

    subprocess.run([sys.executable, "-m", "perf.factory_export"], cwd=REPOSITORY, check=True, timeout=60)

    [stored_round] = scan(WORKSPACE_ROUNDS).collect().to_dicts()
    first_id, second_id = stored_round["findings"]
    assert sorted(stored_round["answers"], key=lambda answer: answer["reason"]) == [
        {"finding": first_id, "answer": "rejected", "reason": "Meant so"},
        {"finding": second_id, "answer": "fixed", "reason": "Renamed"},
    ]
    assert (stored_round["settlements"], stored_round["rulings"]) == (None, None)
