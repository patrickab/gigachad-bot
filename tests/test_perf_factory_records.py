"""What the store of factory records keeps, refuses and answers (`perf/factory_records.py`)."""

from datetime import UTC, datetime, timedelta
import multiprocessing
from multiprocessing.synchronize import Barrier
from pathlib import Path
import stat

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from perf.factory_records import Table, scan, sizes, upsert
from perf.recorder import data_dir

NOW = datetime.now(UTC).replace(microsecond=0)
STEP = pl.Struct({"name": pl.String, "exits": pl.List(pl.Int64)})
RUNS = Table(
    name="runs",
    schema=pl.Schema({"wave": pl.String, "run": pl.Int64, "cost": pl.Float64, "steps": pl.List(STEP), "last": STEP}),
    key=("wave", "run"),
    holds_text=False,
)
PROMPTS = Table(name="prompts", schema=pl.Schema({"id": pl.String, "prompt": pl.String}), key=("id",), holds_text=True)
WRITES_PER_PROCESS = 25


@pytest.fixture(autouse=True)
def state_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    return tmp_path


def rows_of(table: Table, *rows: dict[str, object]) -> pl.DataFrame:
    """Build rows of a table; a column a row does not name is null, `at` is now."""
    schema = {**table.schema, "at": pl.Datetime("ms", "UTC"), "release": pl.String, "exportedAt": pl.Datetime("ms", "UTC")}
    return pl.DataFrame([{**dict.fromkeys(schema), "at": NOW, "exportedAt": NOW} | row for row in rows], schema=schema)


def run_row(wave: str, run: int = 1, **fields: object) -> dict[str, object]:
    return {"wave": wave, "run": run} | fields


def assert_stored(table: Table, expected: pl.DataFrame) -> None:
    assert_frame_equal(scan(table).collect(), expected, check_row_order=False)


def test_a_repeated_upsert_changes_nothing() -> None:
    rows = rows_of(RUNS, run_row("a", 1, cost=1.5), run_row("a", 2, cost=2.5))

    upsert(RUNS, rows)
    upsert(RUNS, rows)

    assert_stored(RUNS, rows)


def test_a_row_of_a_stored_key_is_replaced_as_a_whole_and_the_others_stay() -> None:
    upsert(RUNS, rows_of(RUNS, run_row("a", 1, cost=1.5, release="old"), run_row("a", 2, cost=2.5)))

    upsert(RUNS, rows_of(RUNS, run_row("a", 1, release="new"), run_row("b", 1)))

    assert_stored(RUNS, rows_of(RUNS, run_row("a", 1, release="new"), run_row("a", 2, cost=2.5), run_row("b", 1)))


REFUSED_ROWS = {
    "a null in the key": rows_of(RUNS, run_row("a", 1), {"wave": "b"}),
    "a repeated key": rows_of(RUNS, run_row("b", 1, cost=1.0), run_row("b", 1, cost=2.0)),
    "a null at": rows_of(RUNS, run_row("b", 1, at=None)),
    "a missing column": rows_of(RUNS, run_row("b", 1)).drop("cost"),
    "a missing common column": rows_of(RUNS, run_row("b", 1)).drop("release"),
    "an unknown column": rows_of(RUNS, run_row("b", 1)).with_columns(extra=pl.lit(1)),
    "a wrong type": rows_of(RUNS, run_row("b", 1)).with_columns(pl.col("cost").cast(pl.Int64)),
    "a wrong type without rows": rows_of(RUNS).with_columns(pl.col("cost").cast(pl.Int64)),
}


@pytest.mark.parametrize("refused_rows", REFUSED_ROWS.values(), ids=REFUSED_ROWS.keys())
def test_a_refused_upsert_leaves_the_stored_rows(refused_rows: pl.DataFrame) -> None:
    stored_rows = rows_of(RUNS, run_row("a", 1, cost=1.5))
    upsert(RUNS, stored_rows)

    with pytest.raises(ValueError):
        upsert(RUNS, refused_rows)

    assert_stored(RUNS, stored_rows)


def upsert_one_by_one(wave: str, both_started: Barrier) -> None:
    both_started.wait(timeout=60)
    for run in range(WRITES_PER_PROCESS):
        upsert(RUNS, rows_of(RUNS, run_row(wave, run)))


def test_two_processes_writing_at_once_lose_no_row() -> None:
    spawning = multiprocessing.get_context("spawn")
    both_started = spawning.Barrier(2)
    writers = [spawning.Process(target=upsert_one_by_one, args=(wave, both_started)) for wave in "ab"]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()

    assert [writer.exitcode for writer in writers] == [0, 0]
    stored_keys = set(scan(RUNS).select("wave", "run").collect().rows())
    assert stored_keys == {(wave, run) for wave in "ab" for run in range(WRITES_PER_PROCESS)}


def test_nulls_stay_null_at_every_depth() -> None:
    rows = rows_of(
        RUNS,
        run_row("a", 1, steps=None, last=None),
        run_row("a", 2, steps=[], last={"name": None, "exits": None}),
        run_row("a", 3, steps=[None, {"name": None, "exits": None}], last={"name": "lint", "exits": [None, 0]}),
        run_row("a", 4, steps=[{"name": "types", "exits": []}], cost=0.0),
    )

    upsert(RUNS, rows)

    assert scan(RUNS).sort("run").collect().rows() == rows.rows()


OLDER_RUNS = Table("runs", pl.Schema({"wave": pl.String, "run": pl.Int64, "cost": pl.Float64}), ("wave", "run"), False)


def test_a_column_an_older_file_lacks_is_null_until_a_row_brings_it() -> None:
    upsert(OLDER_RUNS, rows_of(OLDER_RUNS, run_row("a", cost=1.5)))
    assert_stored(RUNS, rows_of(RUNS, run_row("a", cost=1.5)))

    new_row = run_row("b", steps=[{"name": "lint", "exits": [0]}])
    upsert(RUNS, rows_of(RUNS, new_row))

    assert_stored(RUNS, rows_of(RUNS, run_row("a", cost=1.5), new_row))


def test_a_write_from_an_older_checkout_keeps_the_newer_columns_of_other_rows() -> None:
    newer_row = run_row("a", steps=[{"name": "lint", "exits": [0]}])
    upsert(RUNS, rows_of(RUNS, newer_row))

    upsert(OLDER_RUNS, rows_of(OLDER_RUNS, run_row("b", cost=1.5)))

    assert_stored(RUNS, rows_of(RUNS, newer_row, run_row("b", cost=1.5)))


def checks_table(step: pl.Struct) -> Table:
    return Table("checks", pl.Schema({"id": pl.String, "last": step, "steps": pl.List(step)}), ("id",), False)


OLDER_CHECKS = checks_table(pl.Struct({"name": pl.String}))
CHECKS = checks_table(pl.Struct({"name": pl.String, "exit": pl.Int64}))


def check_row(row_id: str, **step: object) -> dict[str, object]:
    return {"id": row_id, "last": step, "steps": [step]}


def test_a_struct_field_an_older_file_lacks_is_null_and_new_rows_keep_theirs() -> None:
    upsert(OLDER_CHECKS, rows_of(OLDER_CHECKS, check_row("a", name="lint")))
    old_row = check_row("a", name="lint", exit=None)
    assert_stored(CHECKS, rows_of(CHECKS, old_row))

    new_row = check_row("b", name="types", exit=1)
    upsert(CHECKS, rows_of(CHECKS, new_row))

    assert_stored(CHECKS, rows_of(CHECKS, old_row, new_row))


def test_a_write_from_an_older_checkout_keeps_the_newer_struct_fields_of_other_rows() -> None:
    newer_row = check_row("a", name="lint", exit=1)
    upsert(CHECKS, rows_of(CHECKS, newer_row))

    upsert(OLDER_CHECKS, rows_of(OLDER_CHECKS, check_row("b", name="types")))

    assert_stored(CHECKS, rows_of(CHECKS, newer_row, check_row("b", name="types", exit=None)))
    assert_stored(OLDER_CHECKS, rows_of(OLDER_CHECKS, check_row("a", name="lint"), check_row("b", name="types")))


def test_a_stored_struct_field_of_another_type_is_refused_and_the_rows_stay() -> None:
    stored_rows = rows_of(CHECKS, check_row("a", name="lint", exit=1))
    upsert(CHECKS, stored_rows)
    retyped = checks_table(pl.Struct({"name": pl.String, "exit": pl.Float64}))

    with pytest.raises(ValueError):
        upsert(retyped, rows_of(retyped, check_row("b", name="types", exit=0.5)))

    assert_stored(CHECKS, stored_rows)


def test_a_scan_answers_the_rows_of_its_time_despite_a_later_write() -> None:
    first_rows = rows_of(RUNS, run_row("a"))
    upsert(RUNS, first_rows)
    scanned = scan(RUNS)

    upsert(RUNS, rows_of(RUNS, run_row("b")))

    assert_frame_equal(scanned.collect(), first_rows)


def test_an_empty_table_scans_with_all_its_columns() -> None:
    assert_stored(RUNS, rows_of(RUNS))
    assert sizes().is_empty()


def test_texts_figures_and_performance_records_lie_apart_and_private(state_home: Path) -> None:
    upsert(RUNS, rows_of(RUNS, run_row("a")))
    upsert(PROMPTS, rows_of(PROMPTS, {"id": "a", "prompt": "Review this"}))

    [figures_folder] = {path.parent for path in state_home.rglob("runs*")}
    [texts_folder] = {path.parent for path in state_home.rglob("prompts*")}

    assert not texts_folder.is_relative_to(figures_folder)
    assert not figures_folder.is_relative_to(texts_folder)
    for folder in (figures_folder, texts_folder):
        assert not folder.is_relative_to(data_dir())
        assert folder.is_relative_to(data_dir().parent)
        assert stat.S_IMODE(folder.stat().st_mode) == stat.S_IRWXU


def test_the_environment_variable_moves_every_table(state_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAD_FACTORY_RECORDS_DIR", str(state_home / "moved"))

    upsert(RUNS, rows_of(RUNS, run_row("a")))
    upsert(PROMPTS, rows_of(PROMPTS, {"id": "a"}))

    assert [path.name for path in state_home.iterdir()] == ["moved"]


LOGS_SCHEMA = pl.Schema({"id": pl.String, "log": pl.String, "last": STEP})
LOGS = Table("logs", LOGS_SCHEMA, ("id",), holds_text=True, is_split_by_day=True)
YESTERDAY = NOW - timedelta(days=1)


def test_a_table_split_by_day_keeps_one_row_per_key_and_answers_all_days_in_one_scan() -> None:
    upsert(LOGS, rows_of(LOGS, {"id": "a", "log": "old", "at": YESTERDAY}, {"id": "b", "at": YESTERDAY}, {"id": "c"}))

    upsert(LOGS, rows_of(LOGS, {"id": "a", "log": "new", "at": YESTERDAY}, {"id": "d"}))

    rows = rows_of(
        LOGS, {"id": "a", "log": "new", "at": YESTERDAY}, {"id": "b", "at": YESTERDAY}, {"id": "c"}, {"id": "d"}
    )
    assert_stored(LOGS, rows)
    assert scan(LOGS).filter(pl.col("log") == "new").select("id").collect()["id"].to_list() == ["a"]
    assert scan(LOGS).limit(3).collect().height == 3
    assert scan(LOGS).select(pl.len()).collect().item() == 4


def test_a_write_leaves_the_files_of_other_days_untouched(state_home: Path) -> None:
    upsert(LOGS, rows_of(LOGS, {"id": "a", "at": YESTERDAY}))
    written = {path: path.stat() for path in state_home.rglob("*") if path.is_file()}

    upsert(LOGS, rows_of(LOGS, {"id": "b"}))

    assert {path: path.stat() for path in written} == written
    assert scan(LOGS).collect().height == 2


def test_a_table_split_by_day_is_one_row_in_sizes_with_the_sums_of_its_days() -> None:
    long_ago = NOW - timedelta(days=40)
    upsert(LOGS, rows_of(LOGS, {"id": "a", "at": long_ago}))
    [first_day] = sizes().to_dicts()

    upsert(LOGS, rows_of(LOGS, {"id": "b"}, {"id": "c"}, {"id": "d"}))

    [logs] = sizes().to_dicts()
    assert (logs["table"], logs["holds_text"], logs["rows"]) == ("logs", True, 4)
    assert (logs["oldest_at"], logs["newest_at"]) == (long_ago, NOW)
    assert logs["bytes"] > first_day["bytes"]
    assert logs["bytes_per_week"] == pytest.approx(logs["bytes"] * 3 / 4 / 4)


def test_days_an_older_checkout_wrote_are_read_with_the_newer_columns() -> None:
    older_schema = pl.Schema({"id": pl.String, "last": pl.Struct({"name": pl.String})})
    older_logs = Table("logs", older_schema, ("id",), holds_text=True, is_split_by_day=True)
    upsert(older_logs, rows_of(older_logs, {"id": "a", "last": {"name": "lint"}, "at": YESTERDAY}))
    new_row = {"id": "b", "log": "text", "last": {"name": "types", "exits": [0]}}

    upsert(LOGS, rows_of(LOGS, new_row))

    old_row = {"id": "a", "last": {"name": "lint", "exits": None}, "at": YESTERDAY}
    assert_stored(LOGS, rows_of(LOGS, old_row, new_row))


def test_an_empty_table_split_by_day_scans_with_all_its_columns() -> None:
    assert_stored(LOGS, rows_of(LOGS))


def test_sizes_lists_every_table_with_its_weekly_growth() -> None:
    long_ago = NOW - timedelta(days=40)
    upsert(PROMPTS, rows_of(PROMPTS, {"id": "a", "at": long_ago}, {"id": "b"}, {"id": "c"}, {"id": "d"}))
    upsert(RUNS, rows_of(RUNS, run_row("a", at=NOW - timedelta(days=27)), run_row("b")))

    [prompts, runs] = sizes().to_dicts()

    assert (prompts["table"], prompts["holds_text"], prompts["rows"]) == ("prompts", True, 4)
    assert (prompts["oldest_at"], prompts["newest_at"]) == (long_ago, NOW)
    assert prompts["bytes_per_week"] == pytest.approx(prompts["bytes"] * 3 / 4 / 4)
    assert (runs["table"], runs["holds_text"], runs["rows"]) == ("runs", False, 2)
    assert runs["bytes"] > 0
    assert runs["bytes_per_week"] is None
