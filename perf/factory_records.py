"""Keeps records of the agent factory for good, one table per kind of record, and reads them as polars frames.

- Declares the tables of the factory's figures: `WAVES`, `TASKS`, `AGENTS`, `REVIEWS`, `GATES` and `MESSAGES`
- Consumes frames that hold a `Table`'s columns plus `COMMON_COLUMNS`, and `GIGACHAD_FACTORY_RECORDS_DIR`, which moves the root
- Provides `upsert` to store rows, `scan` to read a table, `sizes` to see what the tables take on disk and
  `root_dir`, the folder they lie in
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
from typing import BinaryIO

import polars as pl
from polars.datatypes import DataTypeClass
from polars.io.plugins import register_io_source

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
        The columns of its rows without `COMMON_COLUMNS`. It may grow by new columns and struct fields; any other
        change, also of `key`, needs a migration of the stored file.
    key : tuple[str, ...]
        The columns that identify a row.
    holds_text : bool
        True -> may hold prompts, code or answers, kept in a folder apart
        False -> ids, tags, numbers, times and flags only
    is_split_by_day : bool
        True -> rows are stored apart per UTC day of `at`, for a table too large to rewrite whole. The `at` of a stored
        key must never change, and an `upsert` is all or nothing per day only
        False -> one file, an `upsert` is all or nothing
    """

    name: str
    schema: pl.Schema
    key: tuple[str, ...]
    holds_text: bool
    is_split_by_day: bool = False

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


TIME = pl.Datetime("ms", "UTC")
# Units, names and nesting are those of `FiguresExport` in packages/agent-factory/src/answers.ts.
SEVERITY_COUNTS = pl.List(pl.Struct({"severity": pl.String, "count": pl.Int64}))
WAKE_UPS = pl.List(pl.Struct({"reason": pl.String, "count": pl.Int64, "acted": pl.Int64, "cost": pl.Float64}))
RUNTIME_PARTS = pl.List(pl.Struct({"part": pl.String, "ms": pl.Float64}))
CODER_FLOW = pl.Struct(
    {"averageRunning": pl.Float64, "peakRunning": pl.Int64, "averageFree": pl.Float64, "peakFree": pl.Int64}
)
LONGEST_CHAIN = pl.Struct(
    {
        "keys": pl.List(pl.String),
        "ms": pl.Float64,
        "codingMs": pl.Float64,
        "notCodingMs": pl.List(pl.Struct({"state": pl.String, "ms": pl.Float64})),
    }
)
FLOW = pl.Struct({"coders": CODER_FLOW, "longestChain": LONGEST_CHAIN, "idleMs": pl.Float64})
TASK_ROUNDS = pl.List(
    pl.Struct(
        {
            "round": pl.Int64,
            "cause": pl.String,
            "startedAt": TIME,
            "endedAt": TIME,
            "agentCpuMs": pl.Float64,
            "commandCpuMs": pl.Float64,
            "cost": pl.Float64,
            "discarded": pl.Boolean,
        }
    )
)
DISCARDED = pl.Struct({"rounds": pl.Int64, "agentCpuMs": pl.Float64, "commandCpuMs": pl.Float64, "cost": pl.Float64})
SESSION_FIGURES = pl.Struct(
    {
        "output": pl.Struct({"total": pl.Int64, "reasoning": pl.Int64, "toolArguments": pl.Int64, "text": pl.Int64}),
        "input": pl.Struct({"total": pl.Int64, "cacheRead": pl.Int64, "cacheWrite": pl.Int64, "uncached": pl.Int64}),
        "tools": pl.List(pl.Struct({"tool": pl.String, "calls": pl.Int64, "outTokens": pl.Int64, "inTokens": pl.Int64})),
        "failedCalls": pl.Int64,
        "probes": pl.Int64,
        "turns": pl.Int64,
        "peakContext": pl.Int64,
        "waitingMs": pl.Float64,
    }
)
CODER_TIME = pl.Struct(
    {
        "modelMs": pl.Float64,
        "toolsMs": pl.Float64,
        "reviewMs": pl.Float64,
        "rounds": pl.List(
            pl.Struct({"round": pl.Int64, "trigger": pl.String, "startedAt": TIME, "endedAt": TIME, "cost": pl.Float64})
        ),
    }
)
CODER_FIGURES = pl.Struct(
    {
        "outputBeforeFirstChange": pl.Int64,
        "linesChanged": pl.Int64,
        "linesPerThousandOutput": pl.Float64,
        "rounds": pl.List(pl.Struct({"round": pl.Int64, "trigger": pl.String})),
        "time": CODER_TIME,
    }
)
ORCHESTRATOR_FIGURES = pl.Struct(
    {
        "beforeFirstTask": pl.Struct({"output": pl.Int64, "input": pl.Int64, "ms": pl.Float64}),
        "tasksCut": pl.Int64,
        "longestChain": pl.Int64,
        "relays": pl.Struct({"changed": pl.Int64, "acknowledged": pl.Int64}),
    }
)
REVIEWER_FIGURES = pl.Struct(
    {
        "findings": SEVERITY_COUNTS,
        "reviews": pl.Struct({"approved": pl.Int64, "rejected": pl.Int64, "failed": pl.Int64}),
        "tokensPerReview": pl.Float64,
        "changeFindings": pl.Struct({"total": pl.Int64, "ledToChange": pl.Int64}),
    }
)
SCOUT_FIGURES = pl.Struct({"tokensPerReport": pl.Int64})

WAVES = Table(
    name="waves",
    schema=pl.Schema(
        {
            "wave": pl.String,
            "tag": pl.String,
            "plan": pl.String,
            "launchRelease": pl.String,
            "releases": pl.List(pl.String),
            "coderModels": pl.List(pl.String),
            "stage": pl.String,
            "isCovered": pl.Boolean,
            "beganAt": TIME,
            "startedAt": TIME,
            "mergedAt": TIME,
            "endedAt": TIME,
            "startToMergeMs": pl.Float64,
            "queuedMs": pl.Float64,
            "mergeHoldMs": pl.Float64,
            "workMs": pl.Float64,
            "wallMs": pl.Float64,
            "cost": pl.Float64,
            "orchestratorCost": pl.Float64,
            "reviewCost": pl.Float64,
            "wakeUps": WAKE_UPS,
            "runtimeParts": RUNTIME_PARTS,
            "agentMs": pl.Float64,
            "flow": FLOW,
        }
    ),
    key=("wave",),
    holds_text=False,
)
TASKS = Table(
    name="tasks",
    schema=pl.Schema(
        {
            "wave": pl.String,
            "task": pl.String,
            "key": pl.String,
            "role": pl.String,
            "state": pl.String,
            "durationMs": pl.Float64,
            "cost": pl.Float64,
            "roundCount": pl.Int64,
            "queuedMs": pl.Float64,
            "modelMs": pl.Float64,
            "toolsMs": pl.Float64,
            "testsMs": pl.Float64,
            "reviewMs": pl.Float64,
            "rounds": TASK_ROUNDS,
            "discarded": DISCARDED,
        }
    ),
    key=("wave", "task"),
    holds_text=False,
)
AGENTS = Table(
    name="agents",
    schema=pl.Schema(
        {
            "wave": pl.String,
            "agent": pl.String,
            "task": pl.String,
            "role": pl.String,
            "tier": pl.String,
            "model": pl.String,
            "startedAt": TIME,
            "wallMs": pl.Float64,
            "cost": pl.Float64,
            "figures": SESSION_FIGURES,
            "coder": CODER_FIGURES,
            "orchestrator": ORCHESTRATOR_FIGURES,
            "reviewer": REVIEWER_FIGURES,
            "scout": SCOUT_FIGURES,
            "launches": pl.Int64,
            "launchChars": pl.List(pl.Struct({"part": pl.String, "chars": pl.Int64})),
        }
    ),
    key=("wave", "agent"),
    holds_text=False,
)
REVIEWS = Table(
    name="reviews",
    schema=pl.Schema(
        {
            "id": pl.String,
            "wave": pl.String,
            "task": pl.String,
            "round": pl.Int64,
            "scope": pl.String,
            "verdict": pl.String,
            "status": pl.String,
            "session": pl.String,
            "tier": pl.String,
            "model": pl.String,
            "thinking": pl.String,
            "findings": SEVERITY_COUNTS,
            "usage": pl.Struct(
                {
                    "input": pl.Int64,
                    "output": pl.Int64,
                    "cacheRead": pl.Int64,
                    "cacheWrite": pl.Int64,
                    "cost": pl.Float64,
                }
            ),
            "wallMs": pl.Float64,
        }
    ),
    key=("id",),
    holds_text=False,
)
GATES = Table(
    name="gates",
    schema=pl.Schema(
        {
            "id": pl.String,
            "kind": pl.String,
            "machine": pl.String,
            "wave": pl.String,
            "plan": pl.String,
            "task": pl.String,
            "queuedAt": TIME,
            "startedAt": TIME,
            "endedAt": TIME,
            "queueMs": pl.Float64,
            "runMs": pl.Float64,
            "outcome": pl.String,
            "steps": pl.List(pl.Struct({"name": pl.String, "durationMs": pl.Float64, "exit": pl.Int64})),
            "tests": pl.Struct({"run": pl.Int64, "failed": pl.Int64}),
            "merges": pl.Int64,
        }
    ),
    key=("id",),
    holds_text=False,
)
MESSAGES = Table(
    name="messages",
    schema=pl.Schema(
        {
            "id": pl.String,
            "kind": pl.String,
            "pool": pl.String,
            "wave": pl.String,
            "fromRole": pl.String,
            "toRole": pl.String,
            "fromTask": pl.String,
            "toTask": pl.String,
            "sentAt": TIME,
            "settledAt": TIME,
            "outcome": pl.String,
            "settleMs": pl.Float64,
            "answeredAt": TIME,
            "answerMs": pl.Float64,
        }
    ),
    key=("id",),
    holds_text=False,
)


def scan(table: Table) -> pl.LazyFrame:
    """Read all rows ever stored, one per key; a column or struct field never stored is null.

    The rows are those stored now; of a table split by day, those stored when the query runs.
    """
    if table.is_split_by_day:
        return _scan_days(table)
    try:
        # Read at once: a file opened later could be replaced between two reads of one query.
        content = _table_path(table).read_bytes()
    except FileNotFoundError:
        return pl.LazyFrame(schema=table.stored_schema)
    return _scan_file(table, content)


def upsert(table: Table, rows: pl.DataFrame) -> None:
    """Store `rows`, each replacing the stored row of its key as a whole, in one step for readers and after a crash.

    Raises ValueError and stores nothing when `rows` do not fit the table or the stored rows have another type.
    In a table split by day, the one step and the check of stored types hold for each day by itself.
    """
    _check_rows(table, rows)
    if rows.is_empty():
        return
    path = _table_path(table)
    _create_private_folder(path.parent)
    with _write_lock(path):
        if not table.is_split_by_day:
            _upsert_file(table, rows, path)
            return
        _create_private_folder(path)
        for (day,), rows_of_day in rows.group_by(pl.col("at").dt.date()):
            _upsert_file(table, rows_of_day, path / f"{day}.parquet")


def sizes() -> pl.DataFrame:
    """Describe every table found on disk, by name; `bytes_per_week` is null for one younger than `GROWTH_WEEKS`."""
    growth_start = datetime.now(UTC) - timedelta(weeks=GROWTH_WEEKS)
    table_sizes = [
        _table_size(path, holds_text, growth_start)
        for holds_text in (False, True)
        for path in _tables_folder(holds_text).glob("*.parquet")
        if _stored_files(path)
    ]
    return pl.DataFrame(table_sizes, schema=SIZES_SCHEMA).sort("table")


def root_dir() -> Path:
    """Return the folder all records and their export's state lie in."""
    if configured := os.environ.get(DIRECTORY_VARIABLE):
        return Path(configured)
    return state_dir() / "factory-records"


def _tables_folder(holds_text: bool) -> Path:
    return root_dir() / ("texts" if holds_text else "figures")


def _table_path(table: Table) -> Path:
    """Return the table's file, or its folder of one file per day."""
    return _tables_folder(table.holds_text) / f"{table.name}.parquet"


def _stored_files(table_path: Path) -> list[Path]:
    """Return the files with the table's rows, oldest day first; none when a split table has no rows yet."""
    return sorted(table_path.glob("*.parquet")) if table_path.is_dir() else [table_path]


def _scan_file(table: Table, source: bytes | BinaryIO) -> pl.LazyFrame:
    frame = pl.scan_parquet(
        source,
        schema=table.stored_schema,
        missing_columns="insert",
        extra_columns="ignore",
        cast_options=pl.ScanCastOptions(missing_struct_fields="insert", extra_struct_fields="ignore"),
    )
    return frame.select(table.stored_schema.names())


def _scan_days(table: Table) -> pl.LazyFrame:
    """Read a table split by day one day after the other, of each only the columns the query needs."""

    def read_days(
        columns: list[str] | None, predicate: pl.Expr | None, row_limit: int | None, _batch_size: int | None
    ) -> Iterator[pl.DataFrame]:
        table_path = _table_path(table)
        if not table_path.exists():
            return
        for path in _stored_files(table_path):
            if row_limit == 0:
                return
            # Opened once: a write replaces the file at the path, never the one held open here.
            with path.open("rb") as file:
                rows = _scan_file(table, file).select(columns or pl.all())
                if row_limit is not None:  # Counts rows before the predicate.
                    first_rows = rows.head(row_limit).collect()
                    row_limit -= first_rows.height
                    rows = first_rows.lazy()
                if predicate is not None:
                    rows = rows.filter(predicate)
                yield rows.collect()

    return register_io_source(read_days, schema=table.stored_schema)


def _upsert_file(table: Table, rows: pl.DataFrame, path: Path) -> None:
    """Put `rows` into the file at `path`, whose write lock the caller holds."""
    if path.exists():
        # Not through `scan`: what only a newer checkout's table has must survive an older one's write.
        stored_rows = pl.read_parquet(path)
        _check_stored_types(table, stored_rows.schema)
        kept_rows = stored_rows.join(rows, on=table.key, how="anti")
        # Relaxed to unite struct fields; it would also widen types, which the check above rules out.
        rows = pl.concat([kept_rows, rows], how="diagonal_relaxed")
    write_parquet(rows, path)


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


def _check_stored_types(table: Table, stored_schema: pl.Schema) -> None:
    for column, declared_type in table.stored_schema.items():
        if column in stored_schema and not _is_same_type(stored_schema[column], declared_type):
            raise ValueError(
                f"Column {column} of {table.name} is stored as {stored_schema[column]}, expected {declared_type}"
            )


def _is_same_type(stored: pl.DataType | DataTypeClass, declared: pl.DataType | DataTypeClass) -> bool:
    """Check that two types agree in all they share; a struct field only one of them has is no difference."""
    if isinstance(stored, pl.List) and isinstance(declared, pl.List):
        return _is_same_type(stored.inner, declared.inner)
    if isinstance(stored, pl.Struct) and isinstance(declared, pl.Struct):
        declared_types = {field.name: field.dtype for field in declared.fields}
        return all(
            _is_same_type(field.dtype, declared_types[field.name])
            for field in stored.fields
            if field.name in declared_types
        )
    return stored == declared


def _table_size(path: Path, holds_text: bool, growth_start: datetime) -> dict[str, object]:
    """Return the table's row of `SIZES_SCHEMA`."""
    byte_count = 0
    ended_at_per_file = []
    for stored_file in _stored_files(path):
        with stored_file.open("rb") as file:
            byte_count += os.fstat(file.fileno()).st_size
            ended_at_per_file.append(pl.read_parquet(file, columns=["at"])["at"])
    ended_at = pl.concat(ended_at_per_file)

    recent_share = (ended_at >= growth_start).sum() / len(ended_at)
    is_old_enough = (ended_at <= growth_start).any()
    bytes_per_week = byte_count * recent_share / GROWTH_WEEKS if is_old_enough else None
    return {
        "table": path.stem,
        "holds_text": holds_text,
        "rows": len(ended_at),
        "bytes": byte_count,
        "oldest_at": ended_at.min(),
        "newest_at": ended_at.max(),
        "bytes_per_week": bytes_per_week,
    }
