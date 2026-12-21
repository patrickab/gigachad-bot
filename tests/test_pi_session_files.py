"""`lib.pi_session_files`: Pi and OMP session files read as thread-view items, the files left untouched."""

import base64
import json
import os
from pathlib import Path

from lib import pi_session_files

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


def test_find_by_file_name_or_by_header(tmp_path):
    named = _write(tmp_path / "sessions" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}.jsonl", PI_ENTRIES)
    other_id = "01a00000-0000-7000-8000-000000000002"
    unnamed = _write(tmp_path / "factory" / "task" / "session.jsonl", [{**PI_ENTRIES[0], "id": other_id}])
    roots = [tmp_path / "sessions", tmp_path / "factory", tmp_path / "missing"]

    assert pi_session_files.find_session_file(SESSION_ID, roots) == named
    assert pi_session_files.find_session_file(other_id, roots) == unnamed
    assert pi_session_files.find_session_file("unknown", roots) is None


def test_listing_is_newest_first_with_title_and_archived_state(tmp_path):
    live_root, archive_root = tmp_path / "sessions", tmp_path / "sessions-archive"
    older = _write(archive_root / "-repo" / "older.jsonl", [{**PI_ENTRIES[0], "id": "older"}])
    newer = _write(live_root / "-repo" / "newer.jsonl", PI_ENTRIES)
    os.utime(older, (1_000_000, 1_000_000))

    listings = pi_session_files.list_sessions([live_root, archive_root])

    assert [listing.path for listing in listings] == [newer, older]
    assert [listing.is_archived for listing in listings] == [False, True]
    assert listings[0].title == "look"


def test_listing_leaves_out_the_subagent_runs_inside_a_session_folder(tmp_path):
    root = tmp_path / "sessions"
    session = _write(root / "-repo" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}.jsonl", OMP_ENTRIES)
    child_id = "01a00000-0000-7000-8000-000000000003"
    child = {**OMP_ENTRIES[1], "id": child_id}
    _write(root / "-repo" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}" / "Scout.jsonl", [child])
    _write(root / "-repo" / "2026-11-02T10-00-00-000Z_other" / "Scout.jsonl", [child])

    listings = pi_session_files.list_sessions([root])

    assert [listing.path for listing in listings] == [session]


def test_an_unnamed_session_is_titled_by_its_first_prompt(tmp_path):
    root = tmp_path / "sessions"
    header = {"type": "session", "version": 3, "id": SESSION_ID, "timestamp": "2026-11-01T10:00:00Z", "cwd": "/repo"}
    prompt = "fix   the\nlogin " + "x" * 300
    _write(root / "-repo" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}.jsonl", [
        header,
        _message("a0", None, role="assistant", content=[{"type": "text", "text": "the user asked"}]),
        _message("u1", "a0", role="user", content=[{"type": "text", "text": prompt}]),
    ])

    [listing] = pi_session_files.list_sessions([root])

    assert listing.title == ("fix the login " + "x" * 300)[: pi_session_files.FIRST_PROMPT_CHARS]


def test_a_session_name_wins_over_the_first_prompt(tmp_path):
    root = tmp_path / "sessions"
    entries = [*PI_ENTRIES, {"type": "session_info", "id": "s1", "parentId": None, "name": "Named"}]
    _write(root / "-repo" / f"2026-11-01T10-00-00-000Z_{SESSION_ID}.jsonl", entries)

    [listing] = pi_session_files.list_sessions([root])

    assert listing.title == "Named"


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
