"""`python -m perf.factory_export [--all]` brings the figure tables of `perf.factory_records` up to date.

- Consumes the factory's `figures.export` action through `lib.factory_client.factory_cli`
- Exits 0 once stored, or with one line when there is no factory or its release lacks the action; anything else exits
  non-zero with the cause on stderr and the stored records whole
"""

import argparse
import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sys

import polars as pl
from polars.datatypes import DataTypeClass

from perf.factory_records import AGENTS, GATES, REVIEWS, TASKS, WAVES, Table, root_dir, scan, upsert

# The app's packages lie in `src/`, which `python -m` from the root does not search.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from lib.factory_client.factory_cli import (  # noqa: E402
    FactoryCallError,
    FactoryPluginMissing,
    factory_actions,
    factory_call,
)
from lib.foundation.atomic_write import write_atomically  # noqa: E402

ACTION = "figures.export"
KNOWN_VERSION = 1
# Ask again for waves that ended shortly before the newest stored one: the factory may have kept their record late.
LATE_RECORD_MARGIN = timedelta(days=7)
LAST_EXPORT_FILE = "last-export.json"
# Waves last: the next export starts from the newest stored wave, so it repeats a run that broke off before them.
WRITE_ORDER = (TASKS, AGENTS, REVIEWS, GATES, WAVES)

# One value of the factory's JSON answer, or its parsed form.
Value = str | int | float | bool | datetime | list["Value"] | dict[str, "Value"] | None
Row = dict[str, Value]


@dataclass(frozen=True)
class FiguresAnswer:
    """The factory's figures: who computed them and their rows by table name."""

    release: str | None
    rows: dict[str, list[Row]]


@dataclass(frozen=True)
class LastExport:
    """The last export that stored everything."""

    release: str | None


async def export_figures(is_full: bool) -> None:
    """Store what the factory's figures tell since the last export, or all of them."""
    last_export = _read_last_export()
    since = None if is_full or last_export is None else _newest_stored_wave_end()
    if since is not None:
        since -= LATE_RECORD_MARGIN

    answer = await _ask_factory(since)
    is_partial_answer = answer is not None and since is not None
    if is_partial_answer and last_export is not None and answer.release != last_export.release:
        answer = await _ask_factory(None)
    if answer is None:
        print(f"Skipped the factory figures export: the installed factory does not know {ACTION}")
        return

    _store(answer)


async def _ask_factory(since: datetime | None) -> FiguresAnswer | None:
    """Return the factory's answer, None when its release does not know the action."""
    params = {} if since is None else {"from": since.isoformat()}
    try:
        answer = await factory_call(ACTION, params)
    except FactoryCallError as refusal:
        # An unknown action and a wrong param share the code `invalid`; the catalogue tells them apart.
        if refusal.code != "invalid" or ACTION in await factory_actions():
            raise
        return None
    if answer["version"] > KNOWN_VERSION:
        raise ValueError(f"{ACTION} answered version {answer['version']}, this checkout knows {KNOWN_VERSION}")
    return FiguresAnswer(answer["release"], {table.name: answer[table.name] for table in WRITE_ORDER})


def _store(answer: FiguresAnswer) -> None:
    exported_at = datetime.now(UTC)
    wave_ends = {wave["wave"]: wave["endedAt"] for wave in answer.rows[WAVES.name]}
    ended_at_of = {
        WAVES.name: lambda row: row["endedAt"],
        TASKS.name: lambda row: wave_ends[row["wave"]],
        AGENTS.name: lambda row: wave_ends[row["wave"]],
        REVIEWS.name: lambda row: row["at"],
        GATES.name: lambda row: row["endedAt"],
    }
    # All frames are built before the first write, so a row that does not fit stores nothing.
    frames = []
    for table in WRITE_ORDER:
        rows = [
            row | {"at": ended_at_of[table.name](row), "release": answer.release, "exportedAt": exported_at}
            for row in answer.rows[table.name]
        ]
        frames.append((table, _frame(table, rows)))

    for table, frame in frames:
        upsert(table, frame)
        print(f"{table.name}: {frame.height} rows written")
    _write_last_export(LastExport(answer.release))


def _frame(table: Table, rows: list[Row]) -> pl.DataFrame:
    """Build the table's columns of `rows`; a field a row lacks is null, one without a column is left out."""
    columns = [
        pl.Series(column, [_parsed(row.get(column), dtype) for row in rows], dtype=dtype, strict=True)
        for column, dtype in table.stored_schema.items()
    ]
    return pl.DataFrame(columns)


def _parsed(value: Value, dtype: pl.DataType | DataTypeClass) -> Value:
    """Turn the ISO times within a JSON value of type `dtype` into datetimes."""
    if isinstance(dtype, pl.Datetime) and isinstance(value, str):
        return datetime.fromisoformat(value)
    if isinstance(dtype, pl.List) and isinstance(value, list):
        return [_parsed(item, dtype.inner) for item in value]
    if isinstance(dtype, pl.Struct) and isinstance(value, dict):
        return {field.name: _parsed(value.get(field.name), field.dtype) for field in dtype.fields}
    return value


def _newest_stored_wave_end() -> datetime | None:
    return scan(WAVES).select(pl.col("at").max()).collect().item()


def _last_export_path() -> Path:
    return root_dir() / LAST_EXPORT_FILE


def _read_last_export() -> LastExport | None:
    try:
        content = _last_export_path().read_text()
    except FileNotFoundError:
        return None
    return LastExport(**json.loads(content))


def _write_last_export(last_export: LastExport) -> None:
    path = _last_export_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, json.dumps({"release": last_export.release}).encode())


def main() -> None:
    parser = argparse.ArgumentParser(description="Bring the stored figures of the agent factory up to date.")
    parser.add_argument("--all", action="store_true", help="ask for every wave the factory still holds")
    is_full = parser.parse_args().all
    try:
        asyncio.run(export_figures(is_full))
    except FactoryPluginMissing as missing:
        print(f"Skipped the factory figures export: {missing}")


if __name__ == "__main__":
    main()
