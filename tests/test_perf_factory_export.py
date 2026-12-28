"""What `python -m perf.factory_export` asks the factory and stores (`perf/factory_export.py`)."""

from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from perf.factory_records import AGENTS, GATES, REVIEWS, TASKS, WAVES, Table, scan

REPOSITORY = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((REPOSITORY / "packages/agent-factory/src/figures-export-sample.json").read_text())
TABLES = (WAVES, TASKS, AGENTS, REVIEWS, GATES)
RELEASE = "a" * 40
ACTION = "figures.export"

# Answers from the files beside it and logs the params of each export call.
STAND_IN = """#!{python}
import json, sys
from pathlib import Path
folder = Path(__file__).parent
if sys.argv[1] == "actions":
    print((folder / "actions.json").read_text())
    sys.exit()
with (folder / "calls.jsonl").open("a") as calls:
    calls.write(sys.stdin.read() + "\\n")
answer = json.loads((folder / "answer.json").read_text())
print(json.dumps(answer))
sys.exit(1 if "error" in answer else 0)
"""


class Factory:
    """A stand-in factory CLI that answers the sample until told otherwise."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.cli = folder / "factory"
        self.cli.write_text(STAND_IN.format(python=sys.executable))
        self.cli.chmod(0o755)
        self.knows([ACTION])
        self.answers(SAMPLE)

    def knows(self, actions: list[str]) -> None:
        (self.folder / "actions.json").write_text(json.dumps({action: {} for action in actions}))

    def answers(self, result: dict[str, object]) -> None:
        (self.folder / "answer.json").write_text(json.dumps({"result": result}))

    def refuses(self, code: str, message: str) -> None:
        (self.folder / "answer.json").write_text(json.dumps({"error": {"code": code, "message": message}}))

    def asked(self) -> list[dict[str, str]]:
        """Return the params of the export calls since the last look."""
        calls = self.folder / "calls.jsonl"
        params = [json.loads(line) for line in calls.read_text().splitlines()]
        calls.unlink()
        return params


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


@pytest.mark.parametrize("table", TABLES, ids=lambda table: table.name)
def test_a_null_of_the_sample_is_null_in_scan(factory: Factory, table: Table) -> None:
    export_successfully()

    for stored, row in zip(scan(table).sort(table.key).collect().to_dicts(), sample_rows(table), strict=True):
        assert_same_nulls(stored, row)


def assert_same_nulls(stored: object, answered: object) -> None:
    """A field is null in the store exactly when the answer has it null or lacks it."""
    assert (stored is None) == (answered is None)
    if isinstance(stored, dict):
        for name, value in stored.items():
            if name not in ("at", "release", "exportedAt"):
                assert_same_nulls(value, answered.get(name))
    if isinstance(stored, list):
        for stored_item, answered_item in zip(stored, answered, strict=True):
            assert_same_nulls(stored_item, answered_item)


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


def assert_skipped(run: subprocess.CompletedProcess[str]) -> None:
    assert run.returncode == 0, run.stderr
    assert len(run.stdout.splitlines()) == 1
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
