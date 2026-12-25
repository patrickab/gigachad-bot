"""Token and cost usage across every harness's session files, for the usage dashboard.

Consumes:
- Pi and OMP session JSONL: assistant `message` entries with `provider`, `model` and `usage` (tokens, `cost`)
- Claude Code project JSONL (`~/.claude/projects`): assistant lines with `message.usage`, no cost
- Codex rollout JSONL (`~/.codex/sessions`): `token_count` events, the model from `turn_context`
- `lib.pi_session_files.session_files`, the walker that leaves dependency folders out

Provides:
- `refresh(pool)`, run by `start(pool)` every `REFRESH_SECONDS` for the backend's lifetime (never in a preview's, which
  refreshes on request only): parses the session files that changed into `usage_records` (priced once, when parsed) and
  rebuilds the days they touch in `usage_daily`
- `usage_report(pool, range, granularity)`: the report the dashboard renders, read from `usage_daily` alone, in the shape
  of ompweb's `UsageReport` (MIT, github.com/ompweb-dev/ompweb), whose dashboard the frontend reuses

- `lib.usage_sync` keeps copies of the other hosts' records in the same tables (`host`, '' for this host's own files), so
  the reports cover every host of the network. `refresh` touches own files alone; `lock`, `replace_copies` and
  `RECORD_COLUMNS` are for that module
- A request copied into several files (an imported thread's engine copy repeats its original) counts once, by `entry_key`, also across
  hosts
- Cost: what the harness wrote into the file, else `_RATES` per million tokens, else unpriced. A change to `_RATES` or a
  parser needs `PARSER_VERSION` raised, so every file is parsed and priced again
- Days split at the server's local midnight; reports lag the files by at most `REFRESH_SECONDS` unless refreshed
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
import contextlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
import json
import logging
import os
from pathlib import Path
import socket
import time
from typing import TYPE_CHECKING, Any, Literal

from config import pi_agent_dir
from lib.pi_session_files import session_files

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

TimeRange = Literal["today", "7d", "30d", "90d", "month", "all"]
Granularity = Literal["daily", "monthly"]

# Bump when parsing changes: every file is parsed again on the next report.
PARSER_VERSION = 1

_HOME = Path.home()
# (root, format) besides Pi's agent folder, which `_files_on_disk` resolves; a root that does not exist is skipped.
_ROOTS: tuple[tuple[Path, str], ...] = (
    (_HOME / ".omp", "pi"),
    (_HOME / ".claude" / "projects", "claude"),
    (_HOME / ".codex" / "sessions", "codex"),
)
# Below the Pi root: installed copies of the factory's code, large and without sessions.
_FACTORY_RELEASES = Path("factory", "releases")

# USD per million tokens (input, output, cache read, cache write), matched by the first family name the model contains.
_RATES: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("opus", (5.0, 25.0, 0.5, 6.25)),
    ("sonnet", (3.0, 15.0, 0.3, 3.75)),
    ("haiku", (1.0, 5.0, 0.1, 1.25)),
    ("codex", (1.25, 10.0, 0.125, 1.25)),
    ("gpt-", (1.25, 10.0, 0.125, 1.25)),
    ("gemini", (1.25, 10.0, 0.125, 1.25)),
)


@dataclass(frozen=True, slots=True)
class _Record:
    entry_key: str
    at: datetime
    provider: str
    model: str
    project: str
    session_id: str
    input: int
    output: int
    cache_read: int
    cache_write: int
    reasoning: int
    reported_cost: float | None


# Parsing ---------------------------------------------------------------------------------------------------------


def _int(value: object) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _when(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value / 1000, UTC)
    return None


def _lines(path: Path, needles: tuple[bytes, ...]) -> Iterator[dict[str, Any]]:
    """The file's JSON lines that contain one of `needles`: skips the large tool output lines without parsing them."""
    with path.open("rb") as file:
        for line in file:
            if any(needle in line for needle in needles):
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    yield value


def _parse_pi(path: Path) -> list[_Record]:
    records: list[_Record] = []
    project, session_id = "", path.stem.rsplit("_", 1)[-1]
    for line in _lines(path, (b'"type":"session"', b'"usage"')):
        if line.get("type") == "session":
            project = str(line.get("cwd") or "")
            session_id = str(line.get("id") or session_id)
            continue
        message = line.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        usage = message.get("usage")
        at = _when(line.get("timestamp")) or _when(message.get("timestamp"))
        if not isinstance(usage, dict) or at is None:
            continue
        cost = usage.get("cost")
        total = cost.get("total") if isinstance(cost, dict) else cost
        records.append(
            _Record(
                entry_key=f"{line.get('id')}@{line.get('timestamp')}",
                at=at,
                provider=str(message.get("provider") or "unknown"),
                model=str(message.get("model") or "unknown"),
                project=project,
                session_id=session_id,
                input=_int(usage.get("input")),
                output=_int(usage.get("output")),
                cache_read=_int(usage.get("cacheRead")),
                cache_write=_int(usage.get("cacheWrite")),
                reasoning=_int(usage.get("reasoningTokens") or usage.get("reasoning")),
                reported_cost=float(total) if isinstance(total, int | float) and total > 0 else None,
            )
        )
    return records


def _parse_claude(path: Path) -> list[_Record]:
    # Claude Code writes one line per content block, each repeating its message's usage: keyed by message id.
    by_message: dict[str, _Record] = {}
    for line in _lines(path, (b'"usage"',)):
        message = line.get("message")
        if line.get("type") != "assistant" or not isinstance(message, dict):
            continue
        usage = message.get("usage")
        at = _when(line.get("timestamp"))
        model = str(message.get("model") or "")
        if not isinstance(usage, dict) or at is None or model in ("", "<synthetic>"):
            continue
        key = str(message.get("id") or line.get("uuid"))
        details = usage.get("output_tokens_details")
        by_message[key] = _Record(
            entry_key=f"claude:{key}",
            at=at,
            provider="anthropic",
            model=model,
            project=str(line.get("cwd") or ""),
            session_id=str(line.get("sessionId") or path.stem),
            input=_int(usage.get("input_tokens")),
            output=_int(usage.get("output_tokens")),
            cache_read=_int(usage.get("cache_read_input_tokens")),
            cache_write=_int(usage.get("cache_creation_input_tokens")),
            reasoning=_int(details.get("thinking_tokens")) if isinstance(details, dict) else 0,
            reported_cost=None,
        )
    return list(by_message.values())


def _parse_codex(path: Path) -> list[_Record]:
    records: list[_Record] = []
    project, session_id, model, last_total = "", path.stem, "unknown", None
    for line in _lines(path, (b'"session_meta"', b'"turn_context"', b'"token_count"')):
        payload = line.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = line.get("type")
        if kind == "session_meta":
            project = str(payload.get("cwd") or project)
            session_id = str(payload.get("id") or session_id)
        elif kind == "turn_context":
            model = str(payload.get("model") or model)
        elif payload.get("type") == "token_count" and isinstance(info := payload.get("info"), dict):
            usage, total = info.get("last_token_usage"), info.get("total_token_usage")
            at = _when(line.get("timestamp"))
            # Codex repeats a `token_count` without a new request: the running total stays the same.
            if not isinstance(usage, dict) or at is None or total == last_total:
                continue
            last_total = total
            cached = _int(usage.get("cached_input_tokens"))
            records.append(
                _Record(
                    entry_key=f"codex:{session_id}@{line.get('timestamp')}",
                    at=at,
                    provider="openai-codex",
                    model=model,
                    project=project,
                    session_id=session_id,
                    input=max(0, _int(usage.get("input_tokens")) - cached),
                    output=_int(usage.get("output_tokens")),
                    cache_read=cached,
                    cache_write=_int(usage.get("cache_write_input_tokens")),
                    reasoning=_int(usage.get("reasoning_output_tokens")),
                    reported_cost=None,
                )
            )
    return records


_PARSERS = {"pi": _parse_pi, "claude": _parse_claude, "codex": _parse_codex}


# Refresh ---------------------------------------------------------------------------------------------------------

REFRESH_SECONDS = 300
_LOCK_KEY = "usage_report.refresh"
RECORD_COLUMNS = (
    "entry_key, at, provider, model, project, session_id, input_tokens, output_tokens,"
    " cache_read_tokens, cache_write_tokens, reasoning_tokens, cost, cost_quality, cache_savings"
)
_last_refresh: datetime | None = None


def _zone() -> str:
    """The server's IANA time zone: reports split days at its midnight."""
    if zone := os.environ.get("TZ", "").lstrip(":"):
        return zone
    link = os.path.realpath("/etc/localtime")
    return link.split("/zoneinfo/", 1)[1] if "/zoneinfo/" in link else "UTC"


@dataclass(frozen=True, slots=True)
class _Stamp:
    """What tells a changed session file: equal stamps mean the stored records still hold."""

    mtime_ns: int
    size: int
    parser_version: int


@dataclass(frozen=True, slots=True)
class _SessionFile:
    kind: str
    stamp: _Stamp


def _stamp_on_disk(path: Path) -> _Stamp | None:
    """None when the file is gone."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return _Stamp(stat.st_mtime_ns, stat.st_size, PARSER_VERSION)


def _files_on_disk() -> dict[str, _SessionFile]:
    """Every harness's session files by path."""
    return {
        str(path): _SessionFile(kind, stamp)
        for root, kind in ((pi_agent_dir(), "pi"), *_ROOTS)
        for path in session_files([root], skipped_folders=[root / _FACTORY_RELEASES])
        if (stamp := _stamp_on_disk(path)) is not None
    }


def _stored_stamps(connection: Connection) -> dict[str, _Stamp]:
    rows = connection.execute("SELECT path, mtime_ns, size, parser_version FROM usage_files WHERE host = '' AND NOT removed")
    return {path: _Stamp(mtime_ns, size, parser_version) for path, mtime_ns, size, parser_version in rows}


def _cost(record: _Record) -> tuple[float, str, float]:
    """(cost, quality, cache savings) of one request."""
    name = record.model.lower()
    rates = next((rates for family, rates in _RATES if family in name), None)
    savings = record.cache_read * (rates[0] - rates[2]) / 1_000_000 if rates else 0.0
    if record.reported_cost is not None:
        return record.reported_cost, "provider_reported", savings
    if rates:
        tokens = (record.input, record.output, record.cache_read, record.cache_write)
        return sum(count * rate for count, rate in zip(tokens, rates, strict=True)) / 1_000_000, "model_priced", savings
    return 0.0, "unpriced", 0.0


def lock(connection: Connection) -> None:
    """Hold every other writer of the usage tables off until the transaction ends."""
    connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (_LOCK_KEY,))


def _days_of(connection: Connection, zone: str, host: str, paths: Iterable[str]) -> set[date]:
    rows = connection.execute(
        "SELECT DISTINCT (at AT TIME ZONE %s)::date FROM usage_records WHERE host = %s AND path = ANY(%s)", (zone, host, list(paths))
    ).fetchall()
    return {day for (day,) in rows}


def _copy_records(connection: Connection, host: str, rows: Iterable[tuple[str, Iterable[object]]]) -> None:
    """Store (path, values of `RECORD_COLUMNS`) rows."""
    with connection.cursor().copy(f"COPY usage_records (host, path, {RECORD_COLUMNS}) FROM STDIN") as copy:
        for path, values in rows:
            copy.write_row((host, path, *values))


def _store(connection: Connection, path: str, stamp: _Stamp, records: list[_Record]) -> None:
    connection.execute("DELETE FROM usage_files WHERE host = '' AND path = %s", (path,))
    connection.execute(
        "INSERT INTO usage_files (path, mtime_ns, size, parser_version, change) VALUES (%s, %s, %s, %s, nextval('usage_changes'))",
        (path, stamp.mtime_ns, stamp.size, stamp.parser_version),
    )
    if not records:
        return
    _copy_records(
        connection,
        "",
        (
            (
                path,
                (
                    record.entry_key,
                    record.at,
                    record.provider,
                    record.model,
                    record.project,
                    record.session_id,
                    record.input,
                    record.output,
                    record.cache_read,
                    record.cache_write,
                    record.reasoning,
                    *_cost(record),
                ),
            )
            for record in {record.entry_key: record for record in records}.values()
        ),
    )


def replace_copies(connection: Connection, host: str, files: Mapping[str, Sequence[tuple]], *, is_restart: bool) -> None:
    """Replace the copies of these files of another host, or with *is_restart* all of its copies, and rebuild their days.

    A file without records loses its copy. The caller holds `lock`.
    """
    zone = _zone()
    replaced = list(files)
    if is_restart:
        replaced = [path for (path,) in connection.execute("SELECT path FROM usage_files WHERE host = %s", (host,)).fetchall()]
    days = _days_of(connection, zone, host, replaced)
    connection.execute("DELETE FROM usage_files WHERE host = %s AND path = ANY(%s)", (host, replaced))
    filled = {path: records for path, records in files.items() if records}
    with connection.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO usage_files (host, path, mtime_ns, size, parser_version) VALUES (%s, %s, 0, 0, 0)",
            [(host, path) for path in filled],
        )
    _copy_records(connection, host, ((path, record) for path, records in filled.items() for record in records))
    days |= _days_of(connection, zone, host, filled)
    if days:
        _rebuild_days(connection, zone, days)


def _sync_files(connection: Connection, zone: str, changed_files: dict[str, _SessionFile], deleted_paths: set[str]) -> set[date]:
    """Bring `usage_files` and `usage_records` level with these files; returns the days that changed."""
    connection.execute(
        "SELECT setval('usage_changes', greatest(nextval('usage_changes'), (extract(epoch FROM clock_timestamp()) * 1000000)::bigint))"
    )
    changed_days: set[date] = set()
    stored_stamps = _stored_stamps(connection) if changed_files else {}
    for path, session_file in changed_files.items():
        # The walk ran before the lock: the file may have grown since, or a concurrent refresh may have stored it.
        stamp = _stamp_on_disk(Path(path))
        if stamp is None or stored_stamps.get(path) == stamp:
            continue
        try:
            records = _PARSERS[session_file.kind](Path(path))
        except OSError:
            continue
        changed_days |= _days_of(connection, zone, "", [path])
        _store(connection, path, stamp, records)
        changed_days |= _days_of(connection, zone, "", [path])
    if deleted_paths:
        changed_days |= _days_of(connection, zone, "", deleted_paths)
        connection.execute("DELETE FROM usage_records WHERE host = '' AND path = ANY(%s)", (list(deleted_paths),))
        connection.execute(
            "UPDATE usage_files SET removed = true, change = nextval('usage_changes')"
            " WHERE host = '' AND NOT removed AND path = ANY(%s)",
            (list(deleted_paths),),
        )
    return changed_days


def _rebuild_days(connection: Connection, zone: str, days: set[date]) -> None:
    """Recompute `usage_daily` for `days` from the deduplicated records. A request on several hosts counts for this one."""
    connection.execute("DELETE FROM usage_daily WHERE day = ANY(%s)", (sorted(days),))
    connection.execute(
        """
        INSERT INTO usage_daily
        SELECT day, provider, model, project, session_id, count(*),
               sum(input_tokens), sum(output_tokens), sum(cache_read_tokens), sum(cache_write_tokens), sum(reasoning_tokens),
               sum(cost),
               coalesce(sum(cost) FILTER (WHERE cost_quality = 'provider_reported'), 0),
               coalesce(sum(input_tokens + output_tokens + cache_read_tokens + cache_write_tokens)
                        FILTER (WHERE cost_quality = 'unpriced'), 0),
               sum(cache_savings),
               host
        FROM (
            SELECT DISTINCT ON (entry_key) *, (at AT TIME ZONE %(zone)s)::date AS day
            FROM usage_records
            -- A day's requests, give or take the zone offset: keeps the deduplication off the rest of the table.
            WHERE at >= %(first)s::date - 2 AND at < %(last)s::date + 2
            ORDER BY entry_key, at, host, path
        ) unique_requests
        WHERE day = ANY(%(days)s)
        GROUP BY day, provider, model, project, session_id, host
        """,
        {"zone": zone, "first": min(days), "last": max(days), "days": sorted(days)},
    )


def refresh(pool: ConnectionPool) -> None:
    """Read the session files that changed since the last refresh and rebuild the days they touch. Blocking.

    - The session folders are walked without a database connection
    - One transaction under an advisory lock parses and stores: concurrent refreshes (backend processes, a forced refresh
      during the periodic one) run one after another, and a report never sees records without their daily sums
    """
    global _last_refresh
    zone = _zone()
    # Read before the walk: a file a concurrent refresh stores during it is then not taken for a deleted one.
    with pool.connection() as connection:
        stored_stamps = _stored_stamps(connection)
    files = _files_on_disk()
    changed_files = {path: file for path, file in files.items() if stored_stamps.get(path) != file.stamp}
    deleted_paths = stored_stamps.keys() - files.keys()
    with pool.connection() as connection, connection.transaction():
        lock(connection)
        days = _sync_files(connection, zone, changed_files, deleted_paths)
        days |= {day for (day,) in connection.execute("SELECT DISTINCT day FROM usage_daily WHERE host IS NULL").fetchall()}
        if not connection.execute("SELECT EXISTS (SELECT FROM usage_daily)").fetchone()[0]:
            # A fresh or emptied daily table: rebuild every day the records cover.
            days |= {
                day
                for (day,) in connection.execute("SELECT DISTINCT (at AT TIME ZONE %s)::date FROM usage_records", (zone,)).fetchall()
            }
        if days:
            _rebuild_days(connection, zone, days)
    _last_refresh = datetime.now(UTC)


async def _refresh_forever(pool: ConnectionPool) -> None:
    while True:
        try:
            await asyncio.to_thread(refresh, pool)
        except Exception:
            log.exception("Usage refresh failed")
        await asyncio.sleep(REFRESH_SECONDS)


_refresher: asyncio.Task[None] | None = None


def start(pool: ConnectionPool) -> None:
    """Refresh now and every `REFRESH_SECONDS` in the background, for the backend's lifetime."""
    global _refresher
    _refresher = asyncio.create_task(_refresh_forever(pool), name="usage-refresh")


async def stop() -> None:
    global _refresher
    if _refresher:
        _refresher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _refresher
        _refresher = None


# Report ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Day:
    day: date
    provider: str
    model: str
    project: str
    session_id: str
    requests: int
    input: int
    output: int
    cache_read: int
    cache_write: int
    reasoning: int
    cost: float
    reported_cost: float
    unpriced_tokens: int
    cache_savings: float
    host: str | None

    @property
    def tokens(self) -> int:
        return self.input + self.output + self.cache_read + self.cache_write


def _first_day(range_: TimeRange, today: date) -> date | None:
    match range_:
        case "today":
            return today
        case "month":
            return today.replace(day=1)
        case "all":
            return None
        case _:
            return today - timedelta(days={"7d": 6, "30d": 29, "90d": 89}[range_])


def _share(part: float, whole: float) -> float:
    return part / whole * 100 if whole else 0.0


def _sum(rows: list[_Day], field: str) -> float:
    return sum(getattr(row, field) for row in rows)


def _totals(rows: list[_Day]) -> dict[str, float]:
    """The token and cost sums every breakdown entry carries."""
    return {
        "cost": _sum(rows, "cost"),
        "tokens": sum(row.tokens for row in rows),
        "inputTokens": _sum(rows, "input"),
        "outputTokens": _sum(rows, "output"),
        "cacheReadTokens": _sum(rows, "cache_read"),
        "cacheWriteTokens": _sum(rows, "cache_write"),
        "reasoningTokens": _sum(rows, "reasoning"),
        "recordsCount": _sum(rows, "requests"),
    }


def _group(rows: list[_Day], key: Callable[[_Day], Hashable]) -> dict[Hashable, list[_Day]]:
    groups: dict[Hashable, list[_Day]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def usage_report(
    pool: ConnectionPool, range_: TimeRange, granularity: Granularity, host_names: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop.

    *host_names* names the hosts by tailnet address, this one by ''; a host without a name shows its address.
    """
    names = {"": socket.gethostname(), **(host_names or {})}
    started = time.monotonic()
    zone = _zone()
    with pool.connection() as connection:
        today = connection.execute("SELECT (now() AT TIME ZONE %s)::date", (zone,)).fetchone()[0]
        first = _first_day(range_, today)
        # Named, not `*`: this release then still reads the table once a later one added a column.
        columns = (
            "day, provider, model, project, session_id, requests, input_tokens, output_tokens, cache_read_tokens,"
            " cache_write_tokens, reasoning_tokens, cost, reported_cost, unpriced_tokens, cache_savings, host"
        )
        query = f"SELECT {columns} FROM usage_daily WHERE %(first)s::date IS NULL OR day >= %(first)s"
        rows = [_Day(*row) for row in connection.execute(query, {"first": first}).fetchall()]
        [(files,)] = connection.execute("SELECT count(*) FROM usage_files WHERE NOT removed").fetchall()

    summary = _totals(rows)
    total_cost, total_tokens = summary["cost"], summary["tokens"]

    def entry(group: list[_Day], **identity: str | int) -> dict[str, Any]:
        totals = _totals(group)
        whole = (totals["cost"], total_cost) if total_cost else (totals["tokens"], total_tokens)
        return {**identity, **totals, "share": _share(*whole)}

    def by_size(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(entries, key=lambda item: (item["cost"], item["tokens"]), reverse=True)

    bucket_format = "%Y-%m" if granularity == "monthly" else "%Y-%m-%d"

    def point(key: str, group: list[_Day]) -> dict[str, Any]:
        parsed = datetime.strptime(key, bucket_format)
        by_provider = _group(group, lambda row: row.provider)
        return {
            "date": key,
            "label": parsed.strftime("%b %Y") if granularity == "monthly" else f"{parsed:%b} {parsed.day}",
            "timestamp": int(parsed.astimezone().timestamp() * 1000),
            "totalCost": _sum(group, "cost"),
            "totalTokens": sum(row.tokens for row in group),
            "byProvider": {p: {"cost": _sum(part, "cost"), "tokens": sum(r.tokens for r in part)} for p, part in by_provider.items()},
        }

    providers = _group(rows, lambda row: row.provider)
    days = _group(rows, lambda row: row.day)
    reported = _sum(rows, "reported_cost")
    unpriced = _share(_sum(rows, "unpriced_tokens"), total_tokens)
    priced = (100 - unpriced) / 100
    input_side = summary["inputTokens"] + summary["cacheReadTokens"] + summary["cacheWriteTokens"]
    return {
        "timeRange": range_,
        "granularity": granularity,
        "summary": {
            "totalCost": total_cost,
            "totalTokens": total_tokens,
            **{key: summary[key] for key in ("inputTokens", "outputTokens", "reasoningTokens", "cacheReadTokens", "cacheWriteTokens")},
            "cacheSavings": _sum(rows, "cache_savings"),
            "activeDays": len(days),
            "tokensPerActiveDay": total_tokens / len(days) if days else 0,
            "cachePercentage": _share(summary["cacheReadTokens"], input_side),
            # Priced tokens split by where their cost came from; unpriced tokens carry no cost, so they count by tokens.
            "costQuality": {
                "providerReported": _share(reported, total_cost) * priced,
                "modelPriced": _share(total_cost - reported, total_cost) * priced,
                "unpriced": unpriced,
            },
        },
        "providers": by_size(
            entry(group, provider=provider, name=provider) for provider, group in providers.items()
        ),
        "timeSeries": [point(key, group) for key, group in sorted(_group(rows, lambda row: row.day.strftime(bucket_format)).items())],
        "modelBreakdown": by_size(
            entry(group, model=model, provider=provider)
            for (model, provider), group in _group(rows, lambda row: (row.model, row.provider)).items()
        ),
        "dayBreakdown": [
            entry(group, date=day.isoformat(), label=f"{day:%b} {day.day}, {day.year}")
            for day, group in sorted(days.items(), reverse=True)
        ],
        "projectBreakdown": by_size(
            entry(
                group,
                project=project,
                projectName=os.path.basename(project.rstrip("/")) or project or "unknown",
                sessionsCount=len({row.session_id for row in group}),
            )
            for project, group in _group(rows, lambda row: row.project).items()
        ),
        "hostBreakdown": by_size(
            entry(group, host=str(host), name=names.get(str(host), str(host)), isCurrent=not host)
            for host, group in _group(rows, lambda row: row.host or "").items()
        ),
        "scanInfo": {
            "transcriptsScanned": files,
            "transcriptsOutsideWindow": 0,
            "usageRecordsCount": int(summary["recordsCount"]),
            "durationSeconds": round(time.monotonic() - started, 2),
            "scannedAt": int((_last_refresh or datetime.now(UTC)).timestamp() * 1000),
        },
    }
