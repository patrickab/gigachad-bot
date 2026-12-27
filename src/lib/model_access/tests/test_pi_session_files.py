"""`lib.model_access.pi_session_files`: Pi and OMP session files read as thread-view items, the files left untouched."""

import base64
import json
import os
from pathlib import Path

import pytest

from lib.model_access import pi_session_files

SESSION_ID = "01a00000-0000-7000-8000-000000000001"
PNG = b"\x89PNG\r\n\x1a\nfake"
PNG_BASE64 = base64.b64encode(PNG).decode()


def _message(entry_id: str, parent_id: str | None, **message) -> dict:
    return {"type": "message", "id": entry_id, "parentId": parent_id, "message": message}


PI_ENTRIES = [
    {"type": "session", "version": 3, "id": SESSION_ID, "timestamp": "2026-11-01T10:00:00Z", "cwd": "/repo"},
    {"type": "model_change", "id": "m1", "parentId": None, "provider": "anthropic", "modelId": "sonnet"},
    {"type": "thinking_level_change", "id": "t1", "parentId": "m1", "thinkingLevel": "low"},
    _message("s1", "t1", role="system", content="prompt"),
    _message(
        "u1",
        "s1",
        role="user",
        content=[{"type": "text", "text": "look"}, {"type": "image", "data": PNG_BASE64, "mimeType": "image/png"}],
    ),
    _message(
        "a1",
        "u1",
        role="assistant",
        content=[
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "reading"},
            {"type": "toolCall", "id": "call-1", "name": "read", "arguments": {"path": "a.py"}},
        ],
    ),
    _message(
        "r1",
        "a1",
        role="toolResult",
        toolCallId="call-1",
        toolName="read",
        isError=False,
        content=[{"type": "text", "text": "x = 1"}],
    ),
    {"type": "custom", "id": "c1", "parentId": "r1", "customType": "factory-state", "data": {"wave": "w1"}},
    {
        "type": "custom_message",
        "id": "cm1",
        "parentId": "c1",
        "customType": "btw",
        "content": "note",
        "details": {"k": 1},
        "display": True,
    },
    {"type": "compaction", "id": "k1", "parentId": "cm1", "summary": "earlier work"},
    _message("abandoned", "k1", role="user", content=[{"type": "text", "text": "the other branch"}]),
    {"type": "label", "id": "l1", "parentId": "k1", "label": "x"},
    _message("a2", "l1", role="assistant", content=[], errorMessage="aborted"),
]

EXPECTED_PI_ITEMS = [
    {
        "itemId": "u1",
        "kind": "user",
        "text": "look",
        "images": [{"url": f"/api/threads/legacy/{SESSION_ID}/images/u1/0", "mimeType": "image/png"}],
        "contextLabels": [],
    },
    {"itemId": "a1:0", "kind": "reasoning", "text": "hmm"},
    {"itemId": "a1:1", "kind": "assistant", "text": "reading"},
    {
        "itemId": "a1:2",
        "kind": "toolCall",
        "callId": "call-1",
        "toolName": "read",
        "args": {"path": "a.py"},
        "result": {"content": "x = 1", "isError": False, "images": []},
    },
    {"itemId": "c1", "kind": "harness", "harness": "pi", "type": "entry/factory-state", "payload": {"data": {"wave": "w1"}}},
    {
        "itemId": "cm1",
        "kind": "harness",
        "harness": "pi",
        "type": "custom/btw",
        "payload": {"content": "note", "details": {"k": 1}, "display": True},
    },
    {"itemId": "k1", "kind": "notice", "level": "info", "text": "earlier work"},
    {"itemId": "a2", "kind": "notice", "level": "error", "text": "aborted"},
]

OMP_ENTRIES = [
    {"type": "title", "v": 1, "title": "Fix login", "source": "auto"},
    {
        "type": "session",
        "version": 3,
        "id": SESSION_ID,
        "timestamp": "2026-09-10T09:19:21Z",
        "cwd": "/home/me",
        "title": "Fix login error",
    },
    {"type": "model_change", "id": "m1", "parentId": None, "model": "github-copilot/gpt-5"},
    _message("u1", "m1", role="user", content=[{"type": "text", "text": "fix it"}]),
    {"type": "title_change", "id": "tc1", "parentId": "u1", "title": "Fix login error"},
    {"type": "credential_pin", "id": "cp1", "parentId": "tc1"},
    _message("a1", "cp1", role="assistant", content=[{"type": "text", "text": "done"}]),
]


def _write(path: Path, entries: list[dict], tail: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries) + tail)
    return path


def test_a_pi_file_maps_its_active_branch_to_items(tmp_path):
    path = _write(tmp_path / "pi.jsonl", PI_ENTRIES)

    transcript = pi_session_files.read_transcript(path, SESSION_ID)

    assert transcript == pi_session_files.SessionTranscript(items=EXPECTED_PI_ITEMS, is_complete=True)


def test_an_edits_result_carries_its_patch(tmp_path):
    result = _message(
        "r1", "a1", role="toolResult", toolCallId="call-1", toolName="edit", isError=False,
        content=[{"type": "text", "text": "Replaced"}], details={"patch": "@@ -1 +1 @@", "firstChangedLine": 1},
    )  # fmt: skip
    path = _write(tmp_path / "pi.jsonl", [*PI_ENTRIES[:6], result])

    items = pi_session_files.read_transcript(path, SESSION_ID).items

    assert items[-1]["result"] == {"content": "Replaced", "isError": False, "images": [], "diff": "@@ -1 +1 @@"}


def test_a_result_carries_the_card_of_its_details(tmp_path):
    card = {"v": 1, "kind": "task", "title": "task started"}
    result = _message(
        "r1", "a1", role="toolResult", toolCallId="call-1", toolName="factory", isError=False,
        content=[{"type": "text", "text": "started"}], details={"card": card},
    )  # fmt: skip
    path = _write(tmp_path / "pi.jsonl", [*PI_ENTRIES[:6], result])

    items = pi_session_files.read_transcript(path, SESSION_ID).items

    assert items[-1]["result"] == {"content": "started", "isError": False, "images": [], "card": card}


def test_a_result_carries_how_long_its_tool_ran(tmp_path):
    result = _message(
        "r1", "a1", role="toolResult", toolCallId="call-1", toolName="bash", isError=False,
        content=[{"type": "text", "text": "ok"}], durationMs=8400,
    )  # fmt: skip
    path = _write(tmp_path / "pi.jsonl", [*PI_ENTRIES[:6], result])

    items = pi_session_files.read_transcript(path, SESSION_ID).items

    assert items[-1]["result"] == {"content": "ok", "isError": False, "images": [], "durationMs": 8400}


def test_an_omp_file_skips_its_own_entry_types(tmp_path):
    path = _write(tmp_path / "omp.jsonl", OMP_ENTRIES)

    transcript = pi_session_files.read_transcript(path, SESSION_ID)

    shown = [(item["itemId"], item["kind"], item["text"]) for item in transcript.items]
    assert shown == [("u1", "user", "fix it"), ("a1", "assistant", "done")]


def test_headers_of_pi_and_omp_files(tmp_path):
    pi_path = _write(tmp_path / "pi.jsonl", PI_ENTRIES)
    omp_path = _write(tmp_path / "omp.jsonl", OMP_ENTRIES)
    foreign_path = _write(tmp_path / "usage.jsonl", [{"type": "usage", "tokens": 3}])

    assert pi_session_files.read_session_header(pi_path) == pi_session_files.SessionHeader(
        session_id=SESSION_ID, cwd="/repo", timestamp="2026-11-01T10:00:00Z", source="pi", title=None
    )
    assert pi_session_files.read_session_header(omp_path) == pi_session_files.SessionHeader(
        session_id=SESSION_ID, cwd="/home/me", timestamp="2026-09-10T09:19:21Z", source="omp", title="Fix login error"
    )
    assert pi_session_files.read_session_header(foreign_path) is None


def test_a_partial_last_line_answers_the_items_read_and_marks_them_incomplete(tmp_path):
    path = _write(tmp_path / "pi.jsonl", PI_ENTRIES[:5], tail='{"type":"message","id":"a1","parentId":"u1","mess')

    transcript = pi_session_files.read_transcript(path, SESSION_ID)

    assert transcript.is_complete is False
    assert [item["itemId"] for item in transcript.items] == ["u1"]


def test_reading_leaves_the_file_bytes_and_mtime_unchanged(tmp_path):
    path = _write(tmp_path / "pi.jsonl", PI_ENTRIES)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    content_before, mtime_before = path.read_bytes(), path.stat().st_mtime_ns

    pi_session_files.read_transcript(path, SESSION_ID)
    pi_session_files.read_image(path, "u1", 0)
    pi_session_files.find_session_file(SESSION_ID, [tmp_path])

    assert (path.read_bytes(), path.stat().st_mtime_ns) == (content_before, mtime_before)


HEADER_LINE = json.dumps(PI_ENTRIES[0]).encode() + b"\n"


def _timed_line(timestamp: str, text: str = "") -> bytes:
    return json.dumps({"type": "custom", "timestamp": timestamp, "data": text}).encode() + b"\n"


LONG_TEXT = "x" * (5 * pi_session_files.FIRST_READ_STEP_BYTES)
UNTIMED_LINES = b'{"type": "custom"}\n{"timestamp": 5}\n{"timestamp": ""}\n[1]\n' + HEADER_LINE


@pytest.mark.parametrize(
    ("content", "expected_time"),
    [
        pytest.param(HEADER_LINE + _timed_line("2") + _timed_line("1"), "1", id="last in file order, not the largest"),
        pytest.param(HEADER_LINE + _timed_line("1") + _timed_line("2", LONG_TEXT), "2", id="longer than a read step"),
        pytest.param(HEADER_LINE + _timed_line("1") + _timed_line("2", LONG_TEXT)[:-9], "1", id="long torn last line"),
        pytest.param(HEADER_LINE + _timed_line("1") + b'{"timestamp": "2", "da', "1", id="torn last line"),
        pytest.param(HEADER_LINE + _timed_line("1") + _timed_line("2").rstrip(), "2", id="no final newline"),
        pytest.param(HEADER_LINE + _timed_line("1") + b"\n \n\n", "1", id="blank last lines"),
        pytest.param(HEADER_LINE + _timed_line("1") + UNTIMED_LINES, "1", id="trailing entries without a timestamp"),
        pytest.param(_timed_line("1") + UNTIMED_LINES * 2_000, "1", id="found on the first line, many steps back"),
        pytest.param(HEADER_LINE + UNTIMED_LINES, None, id="no timestamp but the header's"),
        pytest.param(b"", None, id="empty file"),
    ],
)
def test_the_last_entry_time_read_from_the_end_is_the_one_of_the_whole_file(tmp_path, content, expected_time):
    path = tmp_path / "session.jsonl"
    path.write_bytes(content)

    assert pi_session_files.read_last_entry_time(path) == expected_time
    assert pi_session_files.read_session_facts(path).updated_at == expected_time


def test_find_by_file_name_or_by_header(tmp_path):
    named = _write(tmp_path / "sessions" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}.jsonl", PI_ENTRIES)
    other_id = "01a00000-0000-7000-8000-000000000002"
    unnamed = _write(tmp_path / "factory" / "task" / "session.jsonl", [{**PI_ENTRIES[0], "id": other_id}])
    roots = [tmp_path / "sessions", tmp_path / "factory", tmp_path / "missing"]

    assert pi_session_files.find_session_file(SESSION_ID, roots) == named
    assert pi_session_files.find_session_file(other_id, roots) == unnamed
    assert pi_session_files.find_session_file("unknown", roots) is None


LIVE_FILE = f"sessions/-repo/t_{SESSION_ID}.jsonl"
ARCHIVED_FILE = f"sessions-archive/-repo/t_{SESSION_ID}.jsonl"


# `changes` run between two lookups, in order: (path, id its header then carries; None deletes the file)
@pytest.mark.parametrize(
    ("first_files", "changes", "expected_file"),
    [
        pytest.param([], [(LIVE_FILE, SESSION_ID)], LIVE_FILE, id="appears late"),
        pytest.param([LIVE_FILE], [(LIVE_FILE, None), (ARCHIVED_FILE, SESSION_ID)], ARCHIVED_FILE, id="archived"),
        pytest.param([ARCHIVED_FILE], [(ARCHIVED_FILE, None), (LIVE_FILE, SESSION_ID)], LIVE_FILE, id="unarchived"),
        pytest.param([LIVE_FILE], [(LIVE_FILE, None)], None, id="deleted"),
        pytest.param([LIVE_FILE], [(LIVE_FILE, None), (LIVE_FILE, SESSION_ID)], LIVE_FILE, id="written again"),
        pytest.param([LIVE_FILE], [(LIVE_FILE, "other")], None, id="replaced by another session"),
    ],
)
def test_lookup_follows_what_happened_to_the_files(tmp_path, first_files, changes, expected_file):
    roots = [tmp_path / "sessions", tmp_path / "sessions-archive"]
    for file in first_files:
        _write(tmp_path / file, PI_ENTRIES)
    pi_session_files.find_session_file(SESSION_ID, roots)

    for file, session_id in changes:
        if session_id is None:
            (tmp_path / file).unlink()
        else:
            _write(tmp_path / file, [{**PI_ENTRIES[0], "id": session_id}])

    expected_path = None if expected_file is None else tmp_path / expected_file
    assert pi_session_files.find_session_file(SESSION_ID, roots) == expected_path


def test_a_second_lookup_walks_no_folder_and_a_moved_or_replaced_file_is_found_anew(tmp_path, monkeypatch):
    live_root, archive_root = tmp_path / "sessions", tmp_path / "sessions-archive"
    roots = [live_root, archive_root]
    live = _write(live_root / "-repo" / "session.jsonl", PI_ENTRIES)
    assert pi_session_files.find_session_file(SESSION_ID, roots) == live

    with monkeypatch.context() as patch:
        patch.setattr(os, "walk", lambda *args, **kwargs: pytest.fail("walked the folders"))
        assert pi_session_files.find_session_file(SESSION_ID, roots) == live

    archived = archive_root / "-repo" / "session.jsonl"
    archived.parent.mkdir(parents=True)
    live.rename(archived)
    assert pi_session_files.find_session_file(SESSION_ID, roots) == archived

    _write(archived, [{**PI_ENTRIES[0], "id": "another"}])
    successor = _write(live_root / "-repo" / "successor.jsonl", PI_ENTRIES)
    assert pi_session_files.find_session_file(SESSION_ID, roots) == successor


def test_an_appended_line_shows_in_the_next_read_and_a_caller_cannot_change_it(tmp_path):
    path = _write(tmp_path / "pi.jsonl", PI_ENTRIES[:5])
    pi_session_files.read_transcript(path, SESSION_ID).items[0]["images"].clear()
    pi_session_files.read_transcript(path, SESSION_ID).items[0]["images"].clear()

    assert pi_session_files.read_transcript(path, SESSION_ID).items == EXPECTED_PI_ITEMS[:1]

    with path.open("a") as file:
        file.write(json.dumps(_message("a9", "u1", role="assistant", content=[{"type": "text", "text": "done"}])) + "\n")
    items = pi_session_files.read_transcript(path, SESSION_ID).items
    assert [item["itemId"] for item in items] == ["u1", "a9"]


def test_listing_is_newest_first_with_archived_state(tmp_path):
    live_root, archive_root = tmp_path / "sessions", tmp_path / "sessions-archive"
    older = _write(archive_root / "-repo" / "older.jsonl", [{**PI_ENTRIES[0], "id": "older"}])
    newer = _write(live_root / "-repo" / "newer.jsonl", PI_ENTRIES)
    os.utime(older, (1_000_000, 1_000_000))

    listings = pi_session_files.list_sessions([live_root, archive_root])

    assert [listing.path for listing in listings] == [newer, older]
    assert [listing.is_archived for listing in listings] == [False, True]


def test_listing_leaves_out_the_subagent_runs_inside_a_session_folder(tmp_path):
    root = tmp_path / "sessions"
    session = _write(root / "-repo" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}.jsonl", OMP_ENTRIES)
    child_id = "01a00000-0000-7000-8000-000000000003"
    child = {**OMP_ENTRIES[1], "id": child_id}
    _write(root / "-repo" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}" / "Scout.jsonl", [child])
    _write(root / "-repo" / "2026-11-02T10-00-00-000Z_other" / "Scout.jsonl", [child])

    listings = pi_session_files.list_sessions([root])

    assert [listing.path for listing in listings] == [session]


def _listed_times(root: Path) -> dict[str, float]:
    listings = pi_session_files.list_sessions([root])
    return {listing.header.session_id: listing.updated_at.timestamp() for listing in listings}


def test_a_listing_reads_only_headers_it_does_not_know(tmp_path):
    root = tmp_path / "sessions"
    seen = _write(root / "-repo" / "seen.jsonl", [{**PI_ENTRIES[0], "id": "seen"}])
    replaced = _write(root / "-repo" / "replaced.jsonl", [{**PI_ENTRIES[0], "id": "replaced"}])
    deleted = _write(root / "-repo" / "deleted.jsonl", [{**PI_ENTRIES[0], "id": "deleted"}])
    unfinished = root / "-repo" / "unfinished.jsonl"
    unfinished.write_text('{"type": "session", "id": "unfin')
    assert set(_listed_times(root)) == {"seen", "replaced", "deleted"}

    # Rewritten in place: only a listing that opened the file again would show the new id.
    _write(seen, [{**PI_ENTRIES[0], "id": "reread"}])
    os.replace(_write(tmp_path / "next.jsonl", [{**PI_ENTRIES[0], "id": "replacement"}]), replaced)
    deleted.unlink()
    _write(unfinished, [{**PI_ENTRIES[0], "id": "unfinished"}])
    added = _write(root / "-repo" / "added.jsonl", [{**PI_ENTRIES[0], "id": "added"}])
    changed_times = {seen: 4_000_000, replaced: 3_000_000, unfinished: 2_000_000, added: 1_000_000}
    for path, changed_time in changed_times.items():
        os.utime(path, (changed_time, changed_time))

    assert _listed_times(root) == {
        "seen": 4_000_000,
        "replacement": 3_000_000,
        "unfinished": 2_000_000,
        "added": 1_000_000,
    }


def test_an_imported_copy_and_a_file_flat_in_a_root_are_engine_files(tmp_path):
    root = tmp_path / "sessions"
    _write(root / "-repo" / "terminal.jsonl", [{**PI_ENTRIES[0], "id": "terminal"}])
    _write(root / "-repo" / "copy.jsonl", [{**PI_ENTRIES[0], "id": "copy", "importedFrom": "/elsewhere.jsonl"}])
    _write(root / "flat.jsonl", [{**PI_ENTRIES[0], "id": "flat"}])

    listings = pi_session_files.list_sessions([root])

    engine_ids = {listing.header.session_id for listing in listings if pi_session_files.is_engine_file(listing, [root])}
    assert engine_ids == {"copy", "flat"}


def test_read_image_answers_the_stored_bytes_and_type(tmp_path):
    path = _write(tmp_path / "pi.jsonl", PI_ENTRIES)

    assert pi_session_files.read_image(path, "u1", 0) == pi_session_files.StoredImage(data=PNG, mime_type="image/png")
    assert pi_session_files.read_image(path, "u1", 1) is None
    assert pi_session_files.read_image(path, "missing", 0) is None
