"""Usage of the other hosts: files that changed travel in batches, requests on several hosts count once."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx
import pytest

from lib.machine_sync import usage_sync
from lib.model_access import usage_report
from tests.support.database import database_url_fixture, postgres_pool_fixture  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path

    from psycopg_pool import ConnectionPool

OTHER = "100.64.0.2"


def _write(path: Path, *entries: tuple[str, float]) -> None:
    lines: list[dict] = [{"type": "session", "id": path.stem, "cwd": "/work/alpha"}]
    for entry_id, cost in entries:
        usage = {"input": 10, "output": 1, "cacheRead": 0, "cacheWrite": 0, "cost": {"total": cost}}
        message = {"role": "assistant", "provider": "anthropic", "model": "claude-opus-4-7", "usage": usage}
        lines.append({"type": "message", "id": entry_id, "timestamp": "2026-12-01T10:00:00.000Z", "message": message})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines))


@pytest.fixture
def sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(usage_report, "_ROOTS", ((tmp_path / "sessions", "pi"),))
    monkeypatch.setenv("TZ", "UTC")
    return tmp_path / "sessions"


@pytest.fixture
def pool(postgres_pool: ConnectionPool) -> ConnectionPool:
    with postgres_pool.connection() as connection, connection.transaction():
        connection.execute("TRUNCATE usage_files, usage_records, usage_daily, usage_hosts")
    return postgres_pool


def _record(entry_key: str, cost: float) -> tuple:
    at = datetime(2026, 12, 1, 10, tzinfo=UTC)
    return (entry_key, at, "anthropic", "claude-opus-4-7", "/work/beta", "there", 10, 1, 0, 0, 0, cost, "provider_reported", 0.0)


def _batch(after: int, change: int, files: dict[str, list[tuple]], feed=None) -> usage_sync.UsageChanges:
    return usage_sync.UsageChanges(
        feed=feed or FEED,
        after=after,
        change=change,
        is_last=True,
        files=[usage_sync.UsageFile(path=path, records=records) for path, records in files.items()],
    )


FEED = uuid4()


def _total(pool: ConnectionPool) -> float:
    return usage_report.usage_report(pool, "all", "daily")["summary"]["totalCost"]


def test_a_request_on_both_hosts_counts_once_and_a_refresh_keeps_the_other_hosts_records(sessions, pool) -> None:
    _write(sessions / "here.jsonl", ("shared", 1.0), ("own", 2.0))
    usage_report.refresh(pool)
    shared = "shared@2026-12-01T10:00:00.000Z"

    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 5, {"/there.jsonl": [_record(shared, 1.0), _record("theirs", 4.0)]}))
    assert _total(pool) == pytest.approx(7.0)

    # The other host is off from now on: rebuilding the same day here still counts it
    _write(sessions / "here.jsonl", ("shared", 1.0), ("own", 2.0), ("new", 8.0))
    usage_report.refresh(pool)
    assert _total(pool) == pytest.approx(15.0)


def test_changed_and_removed_files_of_the_other_host_replace_their_copies(sessions, pool) -> None:
    first = {"/a.jsonl": [_record("a", 1.0)], "/b.jsonl": [_record("b", 2.0)]}
    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 2, first))

    second = {"/a.jsonl": [_record("a", 1.0), _record("a2", 4.0)], "/b.jsonl": []}
    assert usage_sync.store_changes(pool, OTHER, (FEED, 2), _batch(2, 4, second))
    assert _total(pool) == pytest.approx(5.0)

    # A second worker that asked before this batch was stored changes nothing
    assert not usage_sync.store_changes(pool, OTHER, (FEED, 2), _batch(2, 4, {"/a.jsonl": []}))
    assert _total(pool) == pytest.approx(5.0)


def test_a_new_database_on_the_other_host_replaces_every_copy(sessions, pool) -> None:
    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 9, {"/old.jsonl": [_record("old", 1.0)]}))

    usage_sync.store_changes(pool, OTHER, (FEED, 9), _batch(0, 1, {"/new.jsonl": [_record("new", 2.0)]}, feed=uuid4()))

    assert _total(pool) == pytest.approx(2.0)


def test_only_own_files_that_changed_are_handed_out_in_batches(sessions, pool, monkeypatch) -> None:
    monkeypatch.setattr(usage_sync, "_FILES_PER_BATCH", 2)
    for name in ("a", "b", "c"):
        _write(sessions / f"{name}.jsonl", (name, 1.0))
    usage_report.refresh(pool)
    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 1, {"/copy.jsonl": [_record("copy", 1.0)]}))

    first = usage_sync.changes_after(pool, None, 0)
    second = usage_sync.changes_after(pool, first.feed, first.change)
    assert ([len(first.files), first.is_last], [len(second.files), second.is_last]) == ([2, False], [1, True])
    names = {file.path.rpartition("/")[2] for file in (*first.files, *second.files)}
    assert names == {"a.jsonl", "b.jsonl", "c.jsonl"}
    assert usage_sync.changes_after(pool, first.feed, second.change).files == []

    # A removed file is announced without records, and handed out again once it is back
    (sessions / "a.jsonl").unlink()
    usage_report.refresh(pool)
    removed = usage_sync.changes_after(pool, first.feed, second.change)
    assert [(file.path, file.records) for file in removed.files] == [(str(sessions / "a.jsonl"), [])]
    _write(sessions / "a.jsonl", ("a", 1.0))
    usage_report.refresh(pool)
    [back] = usage_sync.changes_after(pool, first.feed, removed.change).files
    assert len(back.records) == 1

    # Another database, or one restored from an older backup, starts the copy over
    assert usage_sync.changes_after(pool, uuid4(), 2).after == 0
    assert usage_sync.changes_after(pool, first.feed, 10**18).after == 0


async def test_a_pull_reads_every_batch_and_survives_a_host_that_is_off(sessions, pool, monkeypatch) -> None:
    batches = {0: _batch(0, 1, {"/a.jsonl": [_record("a", 1.0)]}), 1: _batch(1, 2, {"/b.jsonl": [_record("b", 2.0)]})}
    batches[0].is_last = False
    is_off = False

    def answer(request: httpx.Request) -> httpx.Response:
        if is_off:
            raise httpx.ConnectError("off")
        return httpx.Response(200, content=batches[int(request.url.params["after"])].model_dump_json())

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        await usage_sync._pull(client, pool, OTHER)
        assert _total(pool) == pytest.approx(3.0)
        is_off = True
        await usage_sync._pull(client, pool, OTHER)
    assert _total(pool) == pytest.approx(3.0)


def test_a_database_restored_from_a_backup_gives_no_number_twice(sessions, pool) -> None:
    _write(sessions / "a.jsonl", ("a", 1.0))
    usage_report.refresh(pool)
    with pool.connection() as connection:
        [(backup,)] = connection.execute("SELECT last_value FROM usage_changes").fetchall()
    _write(sessions / "b.jsonl", ("b", 1.0))
    usage_report.refresh(pool)
    held = usage_sync.changes_after(pool, None, 0)

    with pool.connection() as connection:
        connection.execute("DELETE FROM usage_files WHERE path LIKE '%%b.jsonl'")
        connection.execute("SELECT setval('usage_changes', %s)", (backup,))
    _write(sessions / "b.jsonl", ("b", 1.0), ("b2", 1.0))
    usage_report.refresh(pool)

    [file] = usage_sync.changes_after(pool, held.feed, held.change).files
    assert file.path.endswith("b.jsonl")


def _hosts(pool: ConnectionPool, range_: usage_report.TimeRange = "all") -> list[tuple[str, bool, float]]:
    report = usage_report.usage_report(pool, range_, "daily", {"": "desk", OTHER: "laptop"})
    hosts = report["hostBreakdown"]
    assert sum(host["cost"] for host in hosts) == pytest.approx(report["summary"]["totalCost"])
    assert sum(host["tokens"] for host in hosts) == report["summary"]["totalTokens"]
    return [(host["name"], host["isCurrent"], host["cost"]) for host in hosts]


def test_the_hosts_add_up_to_the_total_and_a_shared_request_counts_for_this_host(sessions, pool) -> None:
    _write(sessions / "here.jsonl", ("shared", 1.0), ("own", 2.0))
    usage_report.refresh(pool)
    assert _hosts(pool) == [("desk", True, 3.0)]

    shared = "shared@2026-12-01T10:00:00.000Z"
    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 5, {"/there.jsonl": [_record(shared, 1.0), _record("theirs", 4.0)]}))
    assert _hosts(pool) == [("laptop", False, 4.0), ("desk", True, 3.0)]

    (sessions / "here.jsonl").unlink()
    usage_report.refresh(pool)
    assert _hosts(pool) == [("laptop", False, 5.0)]


def test_the_hosts_follow_the_time_range(sessions, pool) -> None:
    today = ("today", datetime.now(UTC), *_record("", 3.0)[2:])
    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 1, {"/a.jsonl": [today, _record("old", 4.0)]}))
    with pool.connection() as connection:
        connection.execute("UPDATE usage_records SET at = at - interval '2 years' WHERE entry_key = 'old'")
        connection.execute("DELETE FROM usage_daily")
    usage_report.refresh(pool)

    assert _hosts(pool, "today") == [("laptop", False, 3.0)]
    assert _hosts(pool) == [("laptop", False, 7.0)]


def test_a_refresh_gives_older_daily_sums_their_host(sessions, pool) -> None:
    usage_sync.store_changes(pool, OTHER, (None, 0), _batch(0, 1, {"/a.jsonl": [_record("theirs", 4.0)]}))
    with pool.connection() as connection:
        connection.execute("UPDATE usage_daily SET host = NULL")
    assert _hosts(pool) == [("desk", True, 4.0)]

    usage_report.refresh(pool)
    assert _hosts(pool) == [("laptop", False, 4.0)]
