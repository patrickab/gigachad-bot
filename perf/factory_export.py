"""`python -m perf.factory_export [--all]` brings the tables of `perf.factory_records` and `perf.review_records` up to date.

- Consumes the factory's actions `figures.export`, `reviews.findings` and `reviews.texts` through
  `lib.factory_client.factory_cli`, and the workspace reviews in the database of `GIGACHAD_DATABASE_URL`
- Has `perf.tool_calls` record the tool calls of the sessions that changed since the last run
- Says in one line what it skips: without a factory, an action its release lacks, a database or sessions
- A failing part leaves its stored records whole and the other parts their turn; the run then exits non-zero with every
  cause on stderr
"""

import argparse
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import batched
import json
import os
from pathlib import Path
import sys

import polars as pl
from polars.datatypes import DataTypeClass
import psycopg
from psycopg.rows import DictRow, dict_row

from perf.factory_records import AGENTS, GATES, MESSAGES, REVIEWS, TASKS, WAVES, Table, root_dir, scan, upsert
from perf.review_records import REVIEW_FINDINGS, REVIEW_TEXTS, TRANSLATIONS, WORKSPACE_REVIEWS, WORKSPACE_ROUNDS
from perf.tool_calls import NoSessionsFolder, record_tool_calls

# The app's packages lie in `src/`, which `python -m` from the root does not search.
REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.append(str(REPOSITORY / "src"))

from lib.factory_client.factory_cli import (  # noqa: E402
    FactoryCallError,
    FactoryCliMissing,
    factory_actions,
    factory_call,
)
from lib.foundation.atomic_write import write_atomically  # noqa: E402
from lib.foundation.git import GitError, git_text  # noqa: E402
from lib.storage.db_schema import database_url  # noqa: E402
from lib.threads.workspace_reviews import finding_answers, stored_findings  # noqa: E402

FIGURES_ACTION = "figures.export"
FINDINGS_ACTION = "reviews.findings"
TEXTS_ACTION = "reviews.texts"
KNOWN_VERSION = 1  # of each action's answer
MAX_TEXTS_PER_CALL = 50
# Ask again for waves that ended shortly before the newest stored one: the factory may have kept their record late.
LATE_RECORD_MARGIN = timedelta(days=7)
LAST_EXPORT_FILE = "last-export.json"
# Waves last: the next export starts from the newest stored wave, so it repeats a run that broke off before them.
WRITE_ORDER = (TASKS, AGENTS, REVIEWS, WORKSPACE_REVIEWS, GATES, MESSAGES, WAVES)
WORKSPACE_REVIEWS_LIST = "workspaceReviews"
# Tables an older release of the factory does not answer, by the name of their list.
LATER_LISTS = {WORKSPACE_REVIEWS_LIST: WORKSPACE_REVIEWS, "messages": MESSAGES}
UNCHANGED_SCOPE = "unchanged"  # of a review nobody ran
# Who stored a row and when: no reason to store an otherwise equal row again.
STORING_COLUMNS = ("release", "exportedAt", "commit")

# One value of the factory's JSON answer, or its parsed form.
Value = str | int | float | bool | datetime | list["Value"] | dict[str, "Value"] | None
Row = dict[str, Value]


@dataclass(frozen=True)
class Answer:
    """The factory's answer to one action: who computed it and its lists of rows by their name in the answer."""

    release: str | None
    lists: dict[str, list[Row]]


@dataclass(frozen=True)
class FiguresAnswer:
    """The factory's figures: who computed them and their rows by table name, without a table its release lacks."""

    release: str | None
    rows: dict[str, list[Row]]


@dataclass(frozen=True)
class LastExport:
    """The last export that stored everything."""

    release: str | None


async def export_records(is_full: bool) -> None:
    """Store what the factory and the database tell since the last export, or all of it.

    Raises an ExceptionGroup of the failures once every part had its turn.
    """
    failures: list[Exception] = []
    try:
        await _export_from_factory(is_full, failures)
    except FactoryCliMissing as missing:
        print(f"Skipped the factory's records: {missing}")
    _export_from_database(failures)
    with _collecting(failures):
        _record_tool_calls(is_full)
    if failures:
        raise ExceptionGroup("Parts of the factory export failed", failures)


@contextmanager
def _collecting(failures: list[Exception]) -> Iterator[None]:
    """Keep a failure of the block for the end of the run; a missing factory is none."""
    try:
        yield
    except FactoryCliMissing:
        raise
    except Exception as failure:
        failures.append(failure)


async def _export_from_factory(is_full: bool, failures: list[Exception]) -> None:
    last_export = _read_last_export()
    # Without stored findings this is the first export that knows them: older reviews have to come too.
    is_first_export = last_export is None or scan(REVIEW_FINDINGS).limit(1).collect().is_empty()
    since = None if is_full or is_first_export else _newest_stored_wave_end()
    if since is not None:
        since -= LATE_RECORD_MARGIN

    figures = None
    factory_failures: list[Exception] = []
    with _collecting(factory_failures):
        figures = await _ask_figures(since)
        is_other_release = figures is not None and last_export is not None and figures.release != last_export.release
        if since is not None and is_other_release:
            since = None
            figures = await _ask_figures(since)
        if figures is None:
            return
    # Until this run stored everything, also when it is killed, the next one asks for everything: the figures it would
    # start from may be newer than what is missing.
    _last_export_path().unlink(missing_ok=True)
    if figures is not None:
        with _collecting(factory_failures):
            _store_figures(figures)
    with _collecting(factory_failures):
        await _export_findings(since)
    if figures is not None:
        with _collecting(factory_failures):
            await _export_texts(figures)

    failures.extend(factory_failures)
    if figures is not None and not factory_failures:
        _write_last_export(LastExport(figures.release))


async def _ask(action: str, params: Row) -> Answer | None:
    """Return the action's answer; None, said in one line, when the factory's release does not know it."""
    try:
        answer = await factory_call(action, params)
    except FactoryCallError as refusal:
        # An unknown action and a wrong param share the code `invalid`; the catalogue tells them apart.
        if refusal.code != "invalid" or action in await factory_actions():
            raise
        print(f"Skipped {action}: the installed factory does not know it")
        return None
    if answer["version"] > KNOWN_VERSION:
        raise ValueError(f"{action} answered version {answer['version']}, this checkout knows {KNOWN_VERSION}")
    return Answer(answer["release"], {name: value for name, value in answer.items() if isinstance(value, list)})


def _period(since: datetime | None) -> Row:
    return {} if since is None else {"from": since.isoformat()}


async def _ask_figures(since: datetime | None) -> FiguresAnswer | None:
    """Return the figures of the period, None when the factory's release does not know the action."""
    answer = await _ask(FIGURES_ACTION, _period(since))
    if answer is None:
        return None
    rows = {table.name: answer.lists[table.name] for table in WRITE_ORDER if table not in LATER_LISTS.values()}
    rows |= {table.name: answer.lists[name] for name, table in LATER_LISTS.items() if name in answer.lists}
    return FiguresAnswer(answer.release, rows)


def _store_figures(answer: FiguresAnswer) -> None:
    wave_ends = {wave["wave"]: wave["endedAt"] for wave in answer.rows[WAVES.name]}
    ended_at_of = {
        WAVES.name: lambda row: row["endedAt"],
        TASKS.name: lambda row: wave_ends[row["wave"]],
        AGENTS.name: lambda row: wave_ends[row["wave"]],
        REVIEWS.name: lambda row: row["at"],
        WORKSPACE_REVIEWS.name: lambda row: row["at"],
        GATES.name: lambda row: row["endedAt"],
        MESSAGES.name: lambda row: row["sentAt"],
    }
    # All frames are built before the first write, so a row that does not fit stores nothing.
    frames = []
    for table in WRITE_ORDER:
        if table.name not in answer.rows:
            print(f"Skipped {table.name}: the installed factory does not answer them")
            continue
        rows = [row | {"at": ended_at_of[table.name](row)} for row in answer.rows[table.name]]
        frame = _frame(table, rows, answer.release)
        frames.append((table, _without_shrunk_agents(frame) if table is AGENTS else frame))

    for table, frame in frames:
        _write(table, frame)


def _without_shrunk_agents(agents: pl.DataFrame) -> pl.DataFrame:
    """Leave out the agents whose tools read less than stored: `perf.session_cleanup` emptied the session since."""
    tool_tokens = pl.col("figures").struct.field("tools").list.eval(pl.element().struct.field("inTokens")).list.sum()
    stored_tokens = scan(AGENTS).select(*AGENTS.key, storedTokens=tool_tokens).collect()
    is_shrunk = pl.col("storedTokens") > tool_tokens.fill_null(0)
    compared = agents.join(stored_tokens, on=AGENTS.key, how="left", maintain_order="left")
    return compared.filter(~is_shrunk.fill_null(False)).select(agents.columns)


async def _export_findings(since: datetime | None) -> None:
    answer = await _ask(FINDINGS_ACTION, _period(since))
    if answer is not None:
        _write_changes(REVIEW_FINDINGS, _frame(REVIEW_FINDINGS, answer.lists["findings"], answer.release))


async def _export_texts(figures: FiguresAnswer) -> None:
    """Fetch the texts of the answered reviews that a reviewer ran and that have none stored; store them call by call."""
    wave_reviews = [review for review in figures.rows[REVIEWS.name] if review["scope"] != UNCHANGED_SCOPE]
    workspace_reviews = figures.rows.get(WORKSPACE_REVIEWS.name, [])
    ended_at = {review["id"]: review["at"] for review in (*wave_reviews, *workspace_reviews)}
    stored_ids = set(scan(REVIEW_TEXTS).select("id").collect()["id"])
    # By time, so that few calls write the same day of the table again.
    missing_ids = sorted(ended_at.keys() - stored_ids, key=lambda review_id: (ended_at[review_id], review_id))

    for ids in batched(missing_ids, MAX_TEXTS_PER_CALL):
        answer = await _ask(TEXTS_ACTION, {"ids": list(ids)})
        if answer is None:
            return
        rows = [text | {"at": ended_at[text["id"]]} for text in answer.lists["texts"]]
        _write(REVIEW_TEXTS, _frame(REVIEW_TEXTS, rows, answer.release))


def _record_tool_calls(is_full: bool) -> None:
    try:
        session_count = record_tool_calls(is_full)
    except NoSessionsFolder as missing:
        print(f"Skipped tool calls: {missing}", file=sys.stderr)
    else:
        print(f"tool calls: {session_count} changed sessions read")


def _export_from_database(failures: list[Exception]) -> None:
    """Store the ended review rounds of all workspaces and their translations."""
    if not os.environ.get("GIGACHAD_DATABASE_URL"):
        print(f"Skipped {WORKSPACE_ROUNDS.name} and {TRANSLATIONS.name}: GIGACHAD_DATABASE_URL is not set")
        return
    rounds: list[DictRow] = []
    with _collecting(failures):
        rounds = _ended_rounds()
    with _collecting(failures):
        rows = [_round_row(stored_round) for stored_round in rounds]
        _write_changes(WORKSPACE_ROUNDS, _frame(WORKSPACE_ROUNDS, rows, release=None))
    with _collecting(failures):
        commit = _app_commit()
        rows = [_translation_row(stored_round, commit) for stored_round in rounds if stored_round["translation"]]
        _write_changes(TRANSLATIONS, _frame(TRANSLATIONS, rows, release=None))


def _ended_rounds() -> list[DictRow]:
    with psycopg.connect(database_url()) as connection, connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM workspace_reviews WHERE ended_at IS NOT NULL").fetchall()


def _round_row(stored_round: DictRow) -> Row:
    """Build the round's row; a list is null when nothing was recorded, not when it was recorded empty."""
    finding_ids: list[Value] = [finding.id for finding in stored_findings(stored_round)]
    answers: list[Value] = [answer.model_dump() for answer in finding_answers(stored_round).values()]
    settlements = stored_round["earlier"]
    rulings = stored_round["rulings"]
    return {
        "workspace": stored_round["workspace_id"],
        "number": stored_round["number"],
        "startedAt": stored_round["started_at"],
        "at": stored_round["ended_at"],
        "verdict": stored_round["verdict"],
        "failure": stored_round["failure"],
        "tree": stored_round["reviewed_tree"],
        "findings": finding_ids,
        "answers": answers if stored_round["fix"] else None,
        "settlements": settlements and [each | {"isSettled": each["is_settled"]} for each in settlements],
        "rulings": rulings and [ruling | {"mustFix": ruling["must_fix"]} for ruling in rulings],
    }


def _translation_row(stored_round: DictRow, commit: str | None) -> Row:
    place = {
        "workspace": stored_round["workspace_id"],
        "number": stored_round["number"],
        "startedAt": stored_round["started_at"],
        "tree": stored_round["reviewed_tree"],
    }
    return stored_round["translation"] | place | {"commit": commit}


def _app_commit() -> str | None:
    """Return the commit this checkout runs, None when git does not tell."""
    try:
        return git_text(REPOSITORY, "rev-parse", "HEAD").strip()
    except GitError:
        return None


def _write_changes(table: Table, frame: pl.DataFrame) -> None:
    """Store the rows that are new or differ from the stored one; without any the table's file stays untouched."""
    content_columns = [column for column in frame.columns if column not in STORING_COLUMNS]
    stored_rows = scan(table).select(content_columns).collect()
    _write(table, frame.join(stored_rows, on=content_columns, how="anti", nulls_equal=True))


def _write(table: Table, frame: pl.DataFrame) -> None:
    upsert(table, frame)
    print(f"{table.name}: {frame.height} rows written")


def _frame(table: Table, rows: list[Row], release: str | None) -> pl.DataFrame:
    """Build the table's columns of `rows`; a field a row lacks is null, one without a column is left out."""
    stored_by = {"release": release, "exportedAt": datetime.now(UTC)}
    stored_rows = [row | stored_by for row in rows]
    columns = [
        pl.Series(column, [_parsed(row.get(column), dtype) for row in stored_rows], dtype=dtype, strict=True)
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
    parser = argparse.ArgumentParser(description="Bring the stored records of the agent factory up to date.")
    parser.add_argument("--all", action="store_true", help="ask for every wave the factory still holds")
    asyncio.run(export_records(parser.parse_args().all))


if __name__ == "__main__":
    main()
