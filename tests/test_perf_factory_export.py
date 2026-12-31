"""What `python -m perf.factory_export` asks the factory and stores (`perf/factory_export.py`)."""

from datetime import datetime, timedelta
import json
from pathlib import Path
import signal
import subprocess
import sys

import polars as pl
from polars.testing import assert_frame_equal
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
import pytest

from lib.factory_client.factory_workspaces import WorkspaceFinding, WorkspaceReview
from lib.threads import workspace_reviews
from lib.threads.workspace_reviews import FixReport
from perf.factory_records import AGENTS, GATES, MESSAGES, REVIEWS, TASKS, WAVES, Table, scan
from perf.review_records import REVIEW_FINDINGS, REVIEW_TEXTS, TRANSLATIONS, WORKSPACE_REVIEWS, WORKSPACE_ROUNDS
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401

REPOSITORY = Path(__file__).resolve().parents[1]
FACTORY_SOURCE = REPOSITORY / "packages/agent-factory/src"
SAMPLE = json.loads((FACTORY_SOURCE / "figures-export-sample.json").read_text())
FINDINGS_SAMPLE = json.loads((FACTORY_SOURCE / "review-findings-sample.json").read_text())
TEXTS_SAMPLE = json.loads((FACTORY_SOURCE / "review-texts-sample.json").read_text())
TABLES = (WAVES, TASKS, AGENTS, REVIEWS, GATES, MESSAGES)
RELEASE = "a" * 40
ACTION = "figures.export"
FINDINGS_ACTION = "reviews.findings"
TEXTS_ACTION = "reviews.texts"

# Answers each action from its file beside it, only the asked ids of texts, and logs the params of each call.
# A call for the id in `broken-text` fails, one for the id in `deadly-text` kills the export.
STAND_IN = """#!{python}
import json, os, signal, sys
from pathlib import Path
folder = Path(__file__).parent
action = sys.argv[1]
if action == "actions":
    print((folder / "actions.json").read_text())
    sys.exit()
params = json.load(sys.stdin)
with (folder / "calls.jsonl").open("a") as calls:
    calls.write(json.dumps([action, params]) + "\\n")
def asks_for_text_in(name):
    return (folder / name).exists() and (folder / name).read_text() in params.get("ids", [])
if asks_for_text_in("deadly-text"):
    os.kill(os.getppid(), signal.SIGKILL)
    sys.exit(1)
if asks_for_text_in("broken-text"):
    print(json.dumps({{"error": {{"code": "failed", "message": "broken text"}}}}))
    sys.exit(1)
answer = json.loads((folder / (action + ".json")).read_text())
if "ids" in params and "result" in answer:
    texts = answer["result"]["texts"]
    answer["result"]["texts"] = [text for text in texts if text["id"] in params["ids"]]
print(json.dumps(answer))
sys.exit(1 if "error" in answer else 0)
"""


class Factory:
    """A stand-in factory CLI that answers the samples until told otherwise."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.cli = folder / "factory"
        self.cli.write_text(STAND_IN.format(python=sys.executable))
        self.cli.chmod(0o755)
        self.knows([ACTION, FINDINGS_ACTION, TEXTS_ACTION])
        self.answers(SAMPLE)
        self.answers(FINDINGS_SAMPLE, FINDINGS_ACTION)
        self.answers(TEXTS_SAMPLE, TEXTS_ACTION)

    def knows(self, actions: list[str]) -> None:
        (self.folder / "actions.json").write_text(json.dumps({action: {} for action in actions}))

    def answers(self, result: dict[str, object], action: str = ACTION) -> None:
        (self.folder / f"{action}.json").write_text(json.dumps({"result": result}))

    def refuses(self, code: str, message: str, action: str = ACTION) -> None:
        (self.folder / f"{action}.json").write_text(json.dumps({"error": {"code": code, "message": message}}))

    def asked(self, action: str = ACTION) -> list[dict[str, str]]:
        """Return the params of the action's calls since the last look at any action."""
        calls = self.folder / "calls.jsonl"
        logged_calls = [json.loads(line) for line in calls.read_text().splitlines()]
        calls.unlink()
        return [params for called_action, params in logged_calls if called_action == action]


@pytest.fixture
def factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Factory:
    stand_in = Factory(tmp_path)
    monkeypatch.setenv("AGENT_FACTORY_CLI", str(stand_in.cli))
    monkeypatch.setenv("GIGACHAD_FACTORY_RECORDS_DIR", str(tmp_path / "records"))
    return stand_in


def run_export(*arguments: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "perf.factory_export", *arguments]
    return subprocess.run(command, cwd=REPOSITORY, capture_output=True, text=True, timeout=60, check=False)


def export_successfully(*arguments: str) -> None:
    run = run_export(*arguments)
    assert run.returncode == 0, run.stderr


def stored_rows() -> dict[str, pl.DataFrame]:
    return {table.name: scan(table).drop("exportedAt").collect().sort(table.key) for table in TABLES}


def assert_rows_unchanged(expected: dict[str, pl.DataFrame]) -> None:
    for name, frame in stored_rows().items():
        assert_frame_equal(frame, expected[name])


def sample_rows(table: Table) -> list[dict[str, object]]:
    return sorted(SAMPLE[table.name], key=lambda row: [row[column] for column in table.key])


def test_two_exports_give_each_key_once(factory: Factory) -> None:
    export_successfully()
    export_successfully()

    for table in TABLES:
        stored_keys = scan(table).select(table.key).collect().sort(table.key).rows()
        assert stored_keys == [tuple(row[column] for column in table.key) for row in sample_rows(table)]


def test_a_null_of_the_sample_is_null_in_scan(factory: Factory) -> None:
    export_successfully()

    for table in TABLES:
        assert_same_nulls(scan(table).sort(table.key).collect().to_dicts(), sample_rows(table), table.name)


def assert_same_nulls(stored: object, answered: object, path: str) -> None:
    """A field is null in the store exactly when the answer has it null or lacks it."""
    assert (stored is None) == (answered is None), path
    if isinstance(stored, dict):
        for name, value in stored.items():
            if name not in ("at", "release", "exportedAt"):
                assert_same_nulls(value, answered.get(name), f"{path}.{name}")
    if isinstance(stored, list):
        assert len(stored) == len(answered), path
        for index, (stored_item, answered_item) in enumerate(zip(stored, answered, strict=True)):
            assert_same_nulls(stored_item, answered_item, f"{path}[{index}]")


def column_paths(dtype: pl.DataType, path: str) -> set[str]:
    if isinstance(dtype, pl.List):
        return column_paths(dtype.inner, path)
    if isinstance(dtype, pl.Struct):
        return {path}.union(*(column_paths(field.dtype, f"{path}.{field.name}") for field in dtype.fields))
    return {path}


def field_paths(value: object, path: str) -> set[str]:
    if isinstance(value, list):
        return {path}.union(*(field_paths(item, path) for item in value))
    if isinstance(value, dict):
        return {path}.union(*(field_paths(item, f"{path}.{name}") for name, item in value.items()))
    return {path}


@pytest.mark.parametrize("table", TABLES, ids=lambda table: table.name)
def test_every_field_of_the_sample_has_a_column_and_every_column_a_field(table: Table) -> None:
    columns = set().union(*(column_paths(dtype, name) for name, dtype in table.schema.items()))
    if table is REVIEWS:
        columns.add("at")  # A review's own `at` is the common column.

    fields = set().union(*(field_paths(row, "") for row in SAMPLE[table.name]))

    assert {path.removeprefix(".") for path in fields if path} == columns


def newest_wave_end_less_a_week() -> datetime:
    newest_end = max(datetime.fromisoformat(wave["endedAt"]) for wave in SAMPLE["waves"])
    return newest_end - timedelta(days=7)


def test_the_next_export_asks_from_a_week_before_the_newest_stored_wave(factory: Factory) -> None:
    export_successfully()
    assert factory.asked() == [{}]

    export_successfully()

    [params] = factory.asked()
    assert datetime.fromisoformat(params["from"]) == newest_wave_end_less_a_week()


def test_an_export_asks_for_everything_when_told_to(factory: Factory) -> None:
    export_successfully()
    factory.asked()

    export_successfully("--all")

    assert factory.asked() == [{}]


def test_an_answer_of_another_release_brings_an_export_of_everything(factory: Factory) -> None:
    export_successfully()
    factory.asked()
    factory.answers(SAMPLE | {"release": RELEASE})

    export_successfully()

    assert [sorted(params) for params in factory.asked()] == [["from"], []]
    assert scan(WAVES).collect()["release"].to_list() == [RELEASE, RELEASE]
    export_successfully()
    assert [sorted(params) for params in factory.asked()] == [["from"]]


def test_an_agent_whose_session_was_emptied_keeps_its_stored_figures(factory: Factory) -> None:
    export_successfully()
    before = stored_rows()[AGENTS.name]
    emptied = json.loads(json.dumps(SAMPLE))
    for agent in emptied[AGENTS.name]:
        for tool in (agent["figures"] or {}).get("tools", []):
            tool["inTokens"] = 0
    factory.answers(emptied)

    export_successfully("--all")

    assert_frame_equal(stored_rows()[AGENTS.name], before)


def assert_skipped(run: subprocess.CompletedProcess[str]) -> None:
    assert run.returncode == 0, run.stderr
    factory_lines = [line for line in run.stdout.splitlines() if "GIGACHAD_DATABASE_URL" not in line]
    assert len(factory_lines) == 1
    assert all(frame.is_empty() for frame in stored_rows().values())


def test_a_missing_factory_is_skipped(factory: Factory) -> None:
    factory.cli.unlink()

    assert_skipped(run_export())


def test_a_release_without_the_action_is_skipped(factory: Factory) -> None:
    factory.knows(["waves.list"])
    factory.refuses("invalid", f'unknown action "{ACTION}"')

    assert_skipped(run_export())


FAILURES = {
    "another invalid": (lambda factory: factory.refuses("invalid", "from is no time"), ["from is no time"]),
    "another code": (lambda factory: factory.refuses("failed", "the disk is full"), ["the disk is full"]),
    "a newer version": (lambda factory: factory.answers(SAMPLE | {"version": 2}), ["version 2", "knows 1"]),
    "a wrong type": (
        lambda factory: factory.answers(SAMPLE | {"gates": [SAMPLE["gates"][0] | {"merges": "two"}]}),
        ["two"],
    ),
}


@pytest.mark.parametrize(("break_factory", "causes"), FAILURES.values(), ids=FAILURES.keys())
def test_a_failed_export_names_its_cause_and_leaves_the_stored_rows(
    factory: Factory, break_factory: object, causes: list[str]
) -> None:
    export_successfully()
    rows_before = stored_rows()
    break_factory(factory)

    run = run_export()

    assert run.returncode == 1
    assert all(cause in run.stderr for cause in causes)
    assert_rows_unchanged(rows_before)


def test_an_unknown_enum_value_is_kept_as_text(factory: Factory) -> None:
    factory.answers(SAMPLE | {"gates": [SAMPLE["gates"][0] | {"kind": "a_new_kind"}]})

    export_successfully()

    assert scan(GATES).collect()["kind"].to_list() == ["a_new_kind"]


TEXT_TABLES = (REVIEW_FINDINGS, REVIEW_TEXTS, WORKSPACE_ROUNDS, TRANSLATIONS)
THREAD = "thread"
WORKSPACE = "workspace"
FINDING = WorkspaceFinding(id="f1", file="a.py", line=1, severity="high", claim="It breaks", failing_scenario=None, fix=None)
TRANSLATION = {
    "answer": "{}", "request": "tldr", "contract": "finding_translation", "model": "cheap", "usd": None, "seconds": 1.5,
    "at": "2025-01-02T10:00:00+00:00",
}


@pytest.fixture
def pool(postgres_pool: ConnectionPool, database_url: str, clean_database: None, monkeypatch: pytest.MonkeyPatch) -> ConnectionPool:
    """The database the export reads, with one ended and translated review round and a running one."""
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    with postgres_pool.connection() as connection:
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)", (THREAD, create_user(postgres_pool)))
    review = WorkspaceReview(state="done", verdict="changes", findings=[FINDING], has_brief=False, reviewed_tree="tree")
    workspace_reviews.record_start(postgres_pool, WORKSPACE, THREAD)
    workspace_reviews.record_end(postgres_pool, WORKSPACE, review)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE workspace_reviews SET translation = %s", (Jsonb(TRANSLATION),))
    workspace_reviews.record_start(postgres_pool, WORKSPACE, THREAD)
    return postgres_pool


def text_files(factory: Factory) -> dict[str, int]:
    """Return when each text table's file was written."""
    return {path.name: path.stat().st_mtime_ns for path in (factory.folder / "records" / "texts").glob("*.parquet")}


def test_a_second_run_asks_for_no_text_it_has_and_rewrites_no_text_table(factory: Factory, pool: ConnectionPool) -> None:
    texts = [text for text in TEXTS_SAMPLE["texts"] if text["id"] != "review-2"]
    factory.answers(TEXTS_SAMPLE | {"texts": texts}, TEXTS_ACTION)
    export_successfully()
    asked_first = {review_id for call in factory.asked(TEXTS_ACTION) for review_id in call["ids"]}
    written = text_files(factory)

    export_successfully("--all")

    run_reviews = {review["id"] for review in SAMPLE["reviews"] if review["scope"] != "unchanged"}
    assert asked_first == run_reviews | {review["id"] for review in SAMPLE["workspaceReviews"]}
    asked_again = {review_id for call in factory.asked(TEXTS_ACTION) for review_id in call["ids"]}
    assert asked_again == asked_first - {text["id"] for text in texts}
    assert written.keys() == {f"{table.name}.parquet" for table in TEXT_TABLES}
    assert text_files(factory) == written


def answer_many_texts(factory: Factory) -> set[str]:
    """Let the factory answer 120 reviews with their texts, which take three calls; return their ids."""
    reviews = [SAMPLE["reviews"][0] | {"id": f"review-{number}", "scope": None} for number in range(120)]
    factory.answers(SAMPLE | {"reviews": reviews, "workspaceReviews": []})
    texts = [TEXTS_SAMPLE["texts"][0] | {"id": review["id"]} for review in reviews]
    factory.answers(TEXTS_SAMPLE | {"texts": texts}, TEXTS_ACTION)
    return {review["id"] for review in reviews}


def test_more_texts_than_one_call_answers_are_fetched_in_several(factory: Factory) -> None:
    answer_many_texts(factory)

    export_successfully()

    assert [len(call["ids"]) for call in factory.asked(TEXTS_ACTION)] == [50, 50, 20]
    assert scan(REVIEW_TEXTS).collect().height == 120


@pytest.mark.parametrize(("trouble", "exit_code"), [("broken-text", 1), ("deadly-text", -signal.SIGKILL)])
def test_texts_fetched_before_a_call_fails_or_the_export_dies_are_kept_and_the_next_export_asks_for_the_rest(
    factory: Factory, trouble: str, exit_code: int
) -> None:
    export_successfully()
    review_ids = answer_many_texts(factory)
    (factory.folder / trouble).write_text(max(review_ids))  # All end at the same time, so the last id comes last.
    assert run_export().returncode == exit_code
    stored_ids = set(scan(REVIEW_TEXTS).collect()["id"]) & review_ids
    assert len(stored_ids) >= 100
    (factory.folder / trouble).unlink()
    (factory.folder / "calls.jsonl").unlink()

    export_successfully()

    calls = [json.loads(line) for line in (factory.folder / "calls.jsonl").read_text().splitlines()]
    assert [params for action, params in calls if action == ACTION] == [{}]
    [text_params] = [params for action, params in calls if action == TEXTS_ACTION]
    assert set(text_params["ids"]) == review_ids - stored_ids
    assert review_ids <= set(scan(REVIEW_TEXTS).collect()["id"])


def test_a_round_deleted_from_the_database_keeps_its_stored_rows(factory: Factory, pool: ConnectionPool) -> None:
    export_successfully()
    with pool.connection() as connection:
        connection.execute("DELETE FROM agent_threads")

    export_successfully()

    [stored_round] = scan(WORKSPACE_ROUNDS).collect().to_dicts()
    assert (stored_round["workspace"], stored_round["number"], stored_round["tree"]) == (WORKSPACE, 1, "tree")
    assert (stored_round["findings"], stored_round["answers"]) == (["f1"], None)
    [translation] = scan(TRANSLATIONS).collect().to_dicts()
    assert translation["at"] == datetime.fromisoformat(TRANSLATION["at"])
    assert {field: translation[field] for field in TRANSLATION if field != "at"} == {
        field: value for field, value in TRANSLATION.items() if field != "at"
    }
    assert translation["commit"] is not None


def test_a_round_that_gets_a_deleted_rounds_number_does_not_replace_its_rows(factory: Factory, pool: ConnectionPool) -> None:
    export_successfully()
    with pool.connection() as connection:
        connection.execute("DELETE FROM agent_threads")
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)", (THREAD, create_user(pool, "next")))
    workspace_reviews.record_start(pool, WORKSPACE, THREAD)
    workspace_reviews.record_end(pool, WORKSPACE, None)
    with pool.connection() as connection:
        connection.execute("UPDATE workspace_reviews SET translation = %s", (Jsonb(TRANSLATION),))

    export_successfully()

    for table in (WORKSPACE_ROUNDS, TRANSLATIONS):
        assert scan(table).select("workspace", "number").collect().rows() == [(WORKSPACE, 1)] * 2


def test_a_users_later_answer_to_a_stored_round_replaces_it(factory: Factory, pool: ConnectionPool) -> None:
    answer = {"finding": "f1", "answer": "rejected", "reason": "Meant so"}
    workspace_reviews.record_fix(pool, WORKSPACE, THREAD, FixReport.model_validate({"summary": "Done", "findings": [answer]}))
    export_successfully()
    ruling = {"finding": "f1", "must_fix": True, "reason": "It breaks"}
    report = {"summary": "Done", "findings": [answer | {"answer": "fixed"}], "user_rulings": [ruling]}
    workspace_reviews.record_fix(pool, WORKSPACE, THREAD, FixReport.model_validate(report))

    export_successfully()

    [stored_round] = scan(WORKSPACE_ROUNDS).collect().to_dicts()
    assert stored_round["answers"] == [answer | {"answer": "fixed"}]
    assert stored_round["rulings"] == [{"finding": "f1", "mustFix": True, "reason": "It breaks"}]


def test_a_factory_without_the_new_actions_and_a_missing_database_still_store_the_figures(factory: Factory) -> None:
    factory.knows([ACTION])
    factory.answers({name: rows for name, rows in SAMPLE.items() if name != "workspaceReviews"})
    for action in (FINDINGS_ACTION, TEXTS_ACTION):
        factory.refuses("invalid", f'unknown action "{action}"', action)

    run = run_export()

    assert run.returncode == 0, run.stderr
    assert len([line for line in run.stdout.splitlines() if line.startswith("Skipped")]) == 4
    assert not any(frame.is_empty() for frame in stored_rows().values())
    assert not text_files(factory)


def break_database(factory: Factory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", f"postgresql:///none?host={factory.folder}")


BROKEN_PARTS = {
    "figures": (lambda factory, _: factory.refuses("failed", "broken", ACTION), [*TABLES, WORKSPACE_REVIEWS, REVIEW_TEXTS]),
    "findings": (lambda factory, _: factory.refuses("failed", "broken", FINDINGS_ACTION), [REVIEW_FINDINGS]),
    "texts": (lambda factory, _: factory.refuses("failed", "broken", TEXTS_ACTION), [REVIEW_TEXTS]),
    "database": (break_database, [WORKSPACE_ROUNDS, TRANSLATIONS]),
}


@pytest.mark.parametrize(("break_part", "missing_tables"), BROKEN_PARTS.values(), ids=BROKEN_PARTS.keys())
def test_a_failing_part_leaves_the_others_stored(
    factory: Factory, pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch, break_part: object, missing_tables: list[Table]
) -> None:
    break_part(factory, monkeypatch)

    run = run_export()

    assert run.returncode == 1
    empty_tables = {table.name for table in (*TABLES, WORKSPACE_REVIEWS, *TEXT_TABLES) if scan(table).collect().is_empty()}
    assert empty_tables == {table.name for table in missing_tables}


def test_the_export_after_a_failed_part_asks_for_everything(factory: Factory) -> None:
    export_successfully()
    factory.refuses("failed", "broken", FINDINGS_ACTION)
    assert run_export().returncode == 1
    factory.answers(FINDINGS_SAMPLE, FINDINGS_ACTION)
    factory.asked()

    export_successfully()

    assert factory.asked(FINDINGS_ACTION) == [{}]
