"""The usage report from session files: each request once, its price, and the sums per time, model and project."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from lib.model_access import usage_report
from tests.support.database import database_url_fixture, postgres_pool_fixture  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path


def _write(path: Path, *lines: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines))
    return path


def _pi_request(entry_id: str, at: str, *, model: str = "claude-opus-4-7", cost: float | None = None) -> dict:
    usage: dict = {"input": 1000, "output": 200, "cacheRead": 4000, "cacheWrite": 0}
    if cost is not None:
        usage["cost"] = {"total": cost}
    return {
        "type": "message",
        "id": entry_id,
        "timestamp": at,
        "message": {"role": "assistant", "provider": "anthropic", "model": model, "usage": usage},
    }


PI_HEADER = {"type": "session", "id": "pi-session", "cwd": "/work/alpha"}


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    folders = {"pi": tmp_path / "pi", "claude": tmp_path / "claude", "codex": tmp_path / "codex"}
    monkeypatch.setattr(usage_report, "_ROOTS", tuple((folder, kind) for kind, folder in folders.items()))
    monkeypatch.setenv("TZ", "UTC")
    return folders


@pytest.fixture
def pool(postgres_pool):
    with postgres_pool.connection() as connection, connection.transaction():
        connection.execute("TRUNCATE usage_files, usage_records, usage_daily, usage_hosts")
    return postgres_pool


def test_a_request_repeated_in_an_imported_copy_counts_once(roots, pool) -> None:
    request = _pi_request("a1", "2026-12-01T10:00:00.000Z", cost=0.5)
    _write(roots["pi"] / "sessions" / "original.jsonl", PI_HEADER, request)
    _write(roots["pi"] / "sessions" / "engine-copy.jsonl", PI_HEADER, request)

    usage_report.refresh(pool)
    report = usage_report.usage_report(pool, "all", "daily")

    assert report["summary"]["totalCost"] == pytest.approx(0.5)
    assert report["scanInfo"]["usageRecordsCount"] == 1
    assert report["scanInfo"]["transcriptsScanned"] == 2


def test_a_request_without_cost_is_priced_from_the_rate_table(roots, pool) -> None:
    _write(roots["pi"] / "s.jsonl", PI_HEADER, _pi_request("a1", "2026-12-01T10:00:00.000Z", cost=1.0))
    _write(roots["pi"] / "t.jsonl", PI_HEADER, _pi_request("b1", "2026-12-01T11:00:00.000Z"))
    _write(roots["pi"] / "u.jsonl", PI_HEADER, _pi_request("c1", "2026-12-01T12:00:00.000Z", model="mystery-model"))

    usage_report.refresh(pool)
    report = usage_report.usage_report(pool, "all", "daily")

    # opus: 1000 input at $5, 200 output at $25, 4000 cache reads at $0.50 per million tokens
    priced = (1000 * 5 + 200 * 25 + 4000 * 0.5) / 1_000_000
    assert report["summary"]["totalCost"] == pytest.approx(1.0 + priced)
    quality = report["summary"]["costQuality"]
    assert quality["unpriced"] == pytest.approx(100 / 3)
    assert quality["providerReported"] + quality["modelPriced"] + quality["unpriced"] == pytest.approx(100)


def test_refresh_follows_changed_and_deleted_files(roots, pool) -> None:
    session = _write(roots["pi"] / "s.jsonl", PI_HEADER, _pi_request("a1", "2026-12-01T10:00:00.000Z", cost=1.0))
    other = _write(roots["pi"] / "t.jsonl", PI_HEADER, _pi_request("b1", "2026-12-02T10:00:00.000Z", cost=2.0))
    usage_report.refresh(pool)

    _write(
        session,
        PI_HEADER,
        _pi_request("a1", "2026-12-01T10:00:00.000Z", cost=1.0),
        _pi_request("a2", "2026-12-01T11:00:00.000Z", cost=4.0),
    )
    other.unlink()
    usage_report.refresh(pool)
    report = usage_report.usage_report(pool, "all", "daily")

    assert [(day["date"], day["cost"]) for day in report["dayBreakdown"]] == [("2026-12-01", pytest.approx(5.0))]


def test_only_dependency_and_release_folders_are_left_out(roots, pool) -> None:
    def write_request(folder: str, entry_id: str) -> None:
        _write(roots["pi"] / folder / "s.jsonl", PI_HEADER, _pi_request(entry_id, "2026-12-01T10:00:00.000Z", cost=1.0))

    write_request("factory/waves/w1/sessions/run-0", "nested")
    write_request("sessions/releases", "folder-named-releases")
    write_request("npm/node_modules/package", "dependency")
    write_request("factory/releases/r1/fixtures", "release")

    usage_report.refresh(pool)
    report = usage_report.usage_report(pool, "all", "daily")

    assert report["scanInfo"]["transcriptsScanned"] == 2
    assert report["summary"]["totalCost"] == pytest.approx(2.0)


def test_a_file_a_concurrent_refresh_stores_during_the_walk_stays(roots, pool, monkeypatch: pytest.MonkeyPatch) -> None:
    walk = usage_report._files_on_disk

    def walk_then_lose_the_race() -> dict:
        files = walk()
        monkeypatch.setattr(usage_report, "_files_on_disk", walk)
        _write(roots["pi"] / "s.jsonl", PI_HEADER, _pi_request("a1", "2026-12-01T10:00:00.000Z", cost=1.0))
        usage_report.refresh(pool)
        return files

    monkeypatch.setattr(usage_report, "_files_on_disk", walk_then_lose_the_race)
    usage_report.refresh(pool)

    assert usage_report.usage_report(pool, "all", "daily")["summary"]["totalCost"] == pytest.approx(1.0)


def test_report_groups_by_day_model_and_project(roots, pool) -> None:
    _write(
        roots["pi"] / "s.jsonl",
        PI_HEADER,
        _pi_request("a1", "2026-12-01T10:00:00.000Z", cost=1.0),
        _pi_request("a2", "2026-12-02T10:00:00.000Z", cost=2.0, model="gpt-5"),
    )
    usage_report.refresh(pool)

    report = usage_report.usage_report(pool, "all", "monthly")

    assert [(point["label"], point["totalCost"]) for point in report["timeSeries"]] == [("Dec 2026", 3.0)]
    assert {(entry["model"], entry["cost"]) for entry in report["modelBreakdown"]} == {("claude-opus-4-7", 1.0), ("gpt-5", 2.0)}
    [project] = report["projectBreakdown"]
    assert (project["projectName"], project["tokens"], project["share"]) == ("alpha", 10400, 100.0)
    assert report["summary"]["tokensPerActiveDay"] == 5200


def test_claude_code_counts_a_message_once_across_its_content_lines(roots, pool) -> None:
    line = {
        "type": "assistant",
        "timestamp": "2026-12-01T10:00:00.000Z",
        "sessionId": "claude-session",
        "cwd": "/work/beta",
        "message": {
            "id": "msg_1",
            "model": "claude-sonnet-4-5",
            "usage": {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        },
    }
    _write(roots["claude"] / "beta" / "claude-session.jsonl", line, line)

    usage_report.refresh(pool)
    report = usage_report.usage_report(pool, "all", "daily")

    assert report["scanInfo"]["usageRecordsCount"] == 1
    assert report["summary"]["totalTokens"] == 150
    assert report["providers"][0]["provider"] == "anthropic"


def test_codex_skips_a_repeated_token_count(roots, pool) -> None:
    def token_count(at: str, total: int) -> dict:
        usage = {"input_tokens": 300, "cached_input_tokens": 100, "output_tokens": 40}
        info = {"last_token_usage": usage, "total_token_usage": {"total_tokens": total}}
        return {"type": "event_msg", "timestamp": at, "payload": {"type": "token_count", "info": info}}

    _write(
        roots["codex"] / "rollout.jsonl",
        {"type": "session_meta", "payload": {"id": "codex-session", "cwd": "/work/gamma"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        token_count("2026-12-01T10:00:00.000Z", 340),
        token_count("2026-12-01T10:00:01.000Z", 340),
    )

    usage_report.refresh(pool)
    report = usage_report.usage_report(pool, "all", "daily")

    assert report["scanInfo"]["usageRecordsCount"] == 1
    assert report["summary"]["inputTokens"] == 200
    assert report["summary"]["cacheReadTokens"] == 100
