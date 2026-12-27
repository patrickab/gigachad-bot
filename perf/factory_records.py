"""Keeps records of the agent factory for good, one table per kind of record, and reads them as polars frames.

- Consumes frames that hold a `Table`'s columns plus `COMMON_COLUMNS`, and `GIGACHAD_FACTORY_RECORDS_DIR`, which moves the root
- Provides `upsert` to store rows, `scan` to read a table and `sizes` to see what the tables take on disk
- Never imported by a serving process: polars would cost it memory and start time
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import fcntl
import os
from pathlib import Path
import re

import polars as pl

from perf.compact import write_parquet
from perf.recorder import state_dir

DIRECTORY_VARIABLE = "GIGACHAD_FACTORY_RECORDS_DIR"
TABLE_NAME_PATTERN = re.compile(r"[a-z_]+")
COMMON_COLUMNS = pl.Schema(
    {
        "at": pl.Datetime("ms", "UTC"),
        "release": pl.String,
        "exportedAt": pl.Datetime("ms", "UTC"),
    }
)
SIZES_SCHEMA = pl.Schema(
    {
        "table": pl.String,
        "holds_text": pl.Boolean,
        "rows": pl.Int64,
        "bytes": pl.Int64,
        "oldest_at": pl.Datetime("ms", "UTC"),
        "newest_at": pl.Datetime("ms", "UTC"),
        "bytes_per_week": pl.Float64,
    }
)
GROWTH_WEEKS = 4


@dataclass(frozen=True)
class Table:
    """A kind of record.

    Attributes
    ----------
    name : str
        Lower case letters and underscores, unique over all tables.
    schema : pl.Schema
        The columns of its rows without `COMMON_COLUMNS`. It grows by new columns only: any other change, also of a
        struct's fields or of `key`, needs a migration of the stored file.
    key : tuple[str, ...]
        The columns that identify a row.
    holds_text : bool
        True -> may hold prompts, code or answers, kept in a folder apart
        False -> ids, tags, numbers, times and flags only
    """

    name: str
    schema: pl.Schema
    key: tuple[str, ...]
    holds_text: bool

    def __post_init__(self) -> None:
        if not TABLE_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(f"A table name must match {TABLE_NAME_PATTERN.pattern}, got {self.name!r}")
        if common_columns := self.schema.keys() & COMMON_COLUMNS.keys():
            raise ValueError(f"Table {self.name} declares columns every table has: {sorted(common_columns)}")
        if not self.key or not set(self.key) <= self.schema.keys():
            raise ValueError(f"The key of table {self.name} must name columns of its schema, got {self.key}")

    @property
    def stored_schema(self) -> pl.Schema:
        """All columns of a stored row."""
        return pl.Schema({**self.schema, **COMMON_COLUMNS})


def scan(table: Table) -> pl.LazyFrame:
    """Read all rows ever stored, one per key, as they are now; a column that was never stored is null."""
    try:
        # Read at once: a file opened later could be replaced between two reads of one query.
        content = _table_path(table).read_bytes()
    except FileNotFoundError:
        return pl.LazyFrame(schema=table.stored_schema)
    frame = pl.scan_parquet(content, schema=table.stored_schema, missing_columns="insert", extra_columns="ignore")
    return frame.select(table.stored_schema.names())


def upsert(table: Table, rows: pl.DataFrame) -> None:
    """Store `rows`, each replacing the stored row of its key as a whole, in one step for readers and after a crash.

    Raises ValueError and stores nothing when `rows` do not fit the table.
    """
    _check_rows(table, rows)
    if rows.is_empty():
        return
    path = _table_path(table)
    _create_private_folder(path.parent)
    with _write_lock(path):
        if path.exists():
            # Not through `scan`: columns that only a newer checkout's table has must survive an older one's write.
            kept_rows = pl.read_parquet(path).join(rows, on=table.key, how="anti")
            rows = pl.concat([kept_rows, rows], how="diagonal")
        write_parquet(rows, path)


def sizes() -> pl.DataFrame:
    """Describe every table found on disk, by name; `bytes_per_week` is null for one younger than `GROWTH_WEEKS`."""
    growth_start = datetime.now(UTC) - timedelta(weeks=GROWTH_WEEKS)
    table_sizes = [
        _table_size(path, holds_text, growth_start)
        for holds_text in (False, True)
        for path in _tables_folder(holds_text).glob("*.parquet")
    ]
    return pl.DataFrame(table_sizes, schema=SIZES_SCHEMA).sort("table")


def _root() -> Path:
    if configured := os.environ.get(DIRECTORY_VARIABLE):
        return Path(configured)
    return state_dir() / "factory-records"


def _tables_folder(holds_text: bool) -> Path:
    return _root() / ("texts" if holds_text else "figures")


def _table_path(table: Table) -> Path:
    return _tables_folder(table.holds_text) / f"{table.name}.parquet"


def _create_private_folder(folder: Path) -> None:
    """Create a folder of tables that only the user can enter, so the files in it need no mode of their own."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(mode=0o700, exist_ok=True)


@contextmanager
def _write_lock(path: Path) -> Iterator[None]:
    """Keep other processes from writing the table at `path`; the kernel frees the lock of a process that died."""
    with path.with_suffix(".lock").open("ab") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def _check_rows(table: Table, rows: pl.DataFrame) -> None:
    expected_types = dict(table.stored_schema)
    actual_types = dict(rows.schema)
    if missing_columns := expected_types.keys() - actual_types.keys():
        raise ValueError(f"Rows for {table.name} lack the columns {sorted(missing_columns)}")
    if unknown_columns := actual_types.keys() - expected_types.keys():
        raise ValueError(f"Rows for {table.name} have the unknown columns {sorted(unknown_columns)}")
    for column, expected_type in expected_types.items():
        if actual_types[column] != expected_type:
            raise ValueError(f"Column {column} of {table.name} must be {expected_type}, got {actual_types[column]}")

    for column in (*table.key, "at"):
        if rows[column].has_nulls():
            raise ValueError(f"Column {column} of {table.name} must not be null")
    if rows.select(table.key).is_duplicated().any():
        raise ValueError(f"Rows for {table.name} repeat a key of {table.key}")


def _table_size(path: Path, holds_text: bool, growth_start: datetime) -> dict[str, object]:
    """Return the table's row of `SIZES_SCHEMA`."""
    content = path.read_bytes()
    ended_at = pl.read_parquet(content, columns=["at"])["at"]

    recent_share = (ended_at >= growth_start).sum() / len(ended_at)
    is_old_enough = (ended_at <= growth_start).any()
    bytes_per_week = len(content) * recent_share / GROWTH_WEEKS if is_old_enough else None
    return {
        "table": path.stem,
        "holds_text": holds_text,
        "rows": len(ended_at),
        "bytes": len(content),
        "oldest_at": ended_at.min(),
        "newest_at": ended_at.max(),
        "bytes_per_week": bytes_per_week,
    }
