"""What is recorded of a session's tool calls (`perf/tool_calls.py`) and what a cleaned session keeps (`perf/session_cleanup.py`)."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path

import polars as pl
import pytest

from perf import session_cleanup
from perf.factory_records import scan
from perf.session_cleanup import CleanedSession, read_tool_analysis
from perf.tool_calls import CLEANED_AT, LAST_RECORDING_FILE, REMOVED_TEXT, TOOL_CALL_TEXTS, TOOL_CALLS, record_tool_calls

NOW = datetime(2026, 5, 20, 12, tzinfo=UTC)
LONG_AGO = NOW - timedelta(days=40)
LAST_WEEK = NOW - timedelta(days=7)
ANALYSED_AT = NOW - timedelta(days=2)
USAGE = {
    "input": 10,
    "output": 100,
    "cacheRead": 1000,
    "cacheWrite": 100,
    "cost": {"input": 10e-6, "output": 100 * 5e-6, "cacheRead": 1000 * 1e-7, "cacheWrite": 100 * 1e-6},
}


class SessionFile:
    """A Pi session file that is written entry by entry."""

    def __init__(self, path: Path, changed_at: datetime, folder: str = "/") -> None:
        self.path = path
        self._changed_at = changed_at
        self._written_at = "2026-04-01T00:00:01Z"
        path.parent.mkdir(exist_ok=True)
        self._write({"type": "session", "id": path.stem, "timestamp": "2026-04-01T00:00:00Z", "cwd": folder})

    def named(self, name: str) -> "SessionFile":
        return self._write({"type": "session_info", "name": name})

    def works_on_a_factory_task(self) -> "SessionFile":
        return self._write({"type": "custom", "customType": "factory-task", "data": {}})

    def resumed(self) -> "SessionFile":
        """Write all that follows after the clean-ups at `NOW`."""
        self._written_at = (NOW + timedelta(hours=1)).isoformat()
        return self

    def says(self, text: str) -> "SessionFile":
        return self._request([{"type": "text", "text": text}])

    def calls(self, call: str, tool: str = "bash", **arguments: str) -> "SessionFile":
        return self._request([{"type": "toolCall", "id": call, "name": tool, "arguments": arguments}])

    def gets(self, call: str, text: str, is_error: bool = False, **fields: object) -> "SessionFile":
        content = [{"type": "text", "text": text}]
        return self._message(role="toolResult", toolCallId=call, content=content, isError=is_error, **fields)

    def prunes(self, call: str, ref: str, original: str, summary: str) -> "SessionFile":
        copy = {"toolCallId": call, "args": {}, "resultText": original}
        self._write({"type": "custom", "customType": "context-prune-index", "data": {"toolCalls": [copy]}})
        details = {"toolCallRefs": [{"shortId": ref, "toolCallId": call}]}
        return self._write({"type": "custom_message", "customType": "context-prune-summary", "content": summary, "details": details})

    def background_job_ends(self, output: str) -> "SessionFile":
        details = {"jobs": [{"jobId": "bg_1", "label": output}]}
        return self._write({"type": "custom_message", "customType": "async-result", "content": output, "details": details})

    def script_stores(self, value: str) -> "SessionFile":
        return self._write({"type": "custom", "customType": "codemode-store", "data": {"set": {"report": [value]}, "delete": []}})

    def entries(self) -> list[dict]:
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def _request(self, content: list[dict]) -> "SessionFile":
        return self._message(role="assistant", provider="p", model="m", content=content, usage=USAGE)

    def _message(self, **message: object) -> "SessionFile":
        return self._write({"type": "message", "message": message})

    def _write(self, entry: dict) -> "SessionFile":
        with self.path.open("a") as file:
            file.write(json.dumps({"timestamp": self._written_at} | entry) + "\n")
        os.utime(self.path, (self._changed_at.timestamp(),) * 2)
        return self


@pytest.fixture(name="sessions", autouse=True)
def sessions_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # The folder an agent's shell names: it holds no sessions, those of the user have to be found from it.
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi/harness-bridge/launch/some-session/agent"))
    monkeypatch.setenv("GIGACHAD_FACTORY_RECORDS_DIR", str(tmp_path / "records"))
    monkeypatch.setattr(session_cleanup, "REPORTS_FOLDER", tmp_path / "reports")
    folder = tmp_path / "pi/sessions"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture(name="analysis")
def analysis_fixture(tmp_path: Path) -> None:
    write_report(tmp_path, "# Round\n\n## Tool calls\n\nNothing odd\n")


def write_report(tmp_path: Path, text: str) -> None:
    folder = tmp_path / "reports"
    folder.mkdir()
    (folder / f"{ANALYSED_AT.astimezone():%Y-%m-%d-%H%M}-analysis.md").write_text(text)


def clean_sessions(is_deleting: bool, now: datetime, open_work: frozenset[str] = frozenset()) -> list[CleanedSession]:
    failures: list[Exception] = []
    cleaned = session_cleanup.clean_sessions(read_tool_analysis(), open_work, is_deleting, now, failures)
    assert failures == []
    return cleaned


def recorded_calls() -> dict[str, dict]:
    """Return the stored rows without the time of storing, which every rewrite changes."""
    return {row["call"]: row for row in scan(TOOL_CALLS).drop("exportedAt").collect().to_dicts()}


@pytest.mark.parametrize(
    ("tool", "text", "outcome"),
    [
        ("bash", "x\n\nCommand exited with code 2", "command_exit"),
        ("bash", "(no output)\n\nCommand exited with code 1", "probe"),
        ("bash", "Command timed out after 5 seconds", "timeout"),
        ("bash", "nope\n\nCommand exited with code 127", "error"),
        ("read", "ENOENT: no such file or directory, access '/x'", "probe"),
        ("edit", "Could not find edits[0] in a.py", "stale_edit"),
        ("factory", 'Validation failed for tool "factory":\n  - action: missing', "invalid_arguments"),
        ("write", "write refused: /x lies outside your worktree", "refused"),
    ],
)
def test_a_failure_is_recorded_with_its_kind(sessions: Path, tool: str, text: str, outcome: str) -> None:
    SessionFile(sessions / "s.jsonl", NOW).calls("a", tool).gets("a", text, is_error=True)

    record_tool_calls(is_full=True)

    assert recorded_calls()["a"]["outcome"] == outcome


def test_a_result_costs_every_request_that_reads_it_until_it_is_pruned(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", NOW).calls("a").gets("a", "x" * 4000).says("1").says("2")
    session.prunes("a", "t1", "x", "Summary").says("3").calls("b", "context_tree_query", toolCallIds="t1")

    record_tool_calls(is_full=True)

    call = recorded_calls()["a"]
    assert (call["requestsInContext"], call["isPruned"], call["lookups"]) == (2, True, 1)
    assert call["contextCost"] == pytest.approx(1000 * (1e-6 + 1e-7))


def test_repeats_and_the_way_back_from_a_failure_are_recorded(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", NOW).calls("failed", command="ls").gets("failed", "no", is_error=True)
    session.calls("same", command="ls").gets("same", "no", is_error=True).calls("fixed").gets("fixed", "ok")

    record_tool_calls(is_full=True)

    calls = recorded_calls()
    assert [calls[name]["callsToRecovery"] for name in ("failed", "same", "fixed")] == [2, 1, None]
    assert [calls[name]["isUnchanged"] for name in ("failed", "same", "fixed")] == [False, True, False]


def test_a_later_recording_adds_the_calls_of_changed_sessions(sessions: Path) -> None:
    SessionFile(sessions / "s.jsonl", NOW).calls("a").gets("a", "ok")
    record_tool_calls(is_full=False)
    SessionFile(sessions / "later.jsonl", datetime.now(UTC) + timedelta(minutes=1)).calls("b").gets("b", "ok")

    assert record_tool_calls(is_full=False) == 1
    assert recorded_calls().keys() == {"a", "b"}


def test_a_failed_call_of_a_script_is_recorded_with_its_cause(sessions: Path) -> None:
    nested = {"id": "a/1", "name": "bash", "status": "error", "arguments": {"command": "git status"}, "error": "timed out"}
    session = SessionFile(sessions / "s.jsonl", NOW).calls("a", "codemode")
    session.gets("a", "ok", nestedCalls={"calls": [nested], "complete": True})

    record_tool_calls(is_full=True)

    call = recorded_calls()["a/1"]
    assert (call["outcome"], call["commandKind"], call["resultTokens"]) == ("timeout", "git", None)
    text = next(text for text in scan(TOOL_CALL_TEXTS).collect().to_dicts() if text["call"] == "a/1")
    assert (text["arguments"], text["failure"]) == ('{"command": "git status"}', "timed out")


def test_a_text_with_half_an_emoji_is_recorded_and_cleaned(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LONG_AGO).calls("a", command="ls \ud83d").gets("a", "ok")

    record_tool_calls(is_full=True)
    clean_sessions(is_deleting=True, now=NOW)

    assert recorded_calls().keys() == {"a"}
    assert session.entries()[1]["message"]["content"][0]["arguments"] == {"command": "ls \ud83d"}


def test_a_session_that_cannot_be_read_does_not_stop_the_others(sessions: Path) -> None:
    broken = SessionFile(sessions / "broken.jsonl", LONG_AGO)
    broken._message(role="toolResult", content=[])
    intact = SessionFile(sessions / "intact.jsonl", LONG_AGO + timedelta(days=1)).calls("a").gets("a", "output")

    with pytest.raises(ExceptionGroup):
        record_tool_calls(is_full=True)
    assert recorded_calls().keys() == {"a"}

    failures: list[Exception] = []
    session_cleanup.clean_sessions(read_tool_analysis(), frozenset(), True, NOW, failures)
    assert len(failures) == 1
    assert REMOVED_TEXT in intact.path.read_text()


def cleaned_names(sessions: Path, before: dict[str, bytes]) -> set[str]:
    return {name for name, content in before.items() if (sessions / f"{name}.jsonl").read_bytes() != content}


@pytest.mark.usefixtures("analysis")
def test_only_analysed_factory_sessions_and_long_idle_ones_are_cleaned(sessions: Path) -> None:
    cases = {
        "analysed-agent": ("coder:1", LAST_WEEK),
        "later-agent": ("coder:2", NOW - timedelta(days=1)),
        "recent-user": ("My plan", LAST_WEEK),
        "old-user": ("My plan", LONG_AGO),
    }
    for file_name, (name, changed_at) in cases.items():
        SessionFile(sessions / f"{file_name}.jsonl", changed_at).named(name).calls("a").gets("a", "output " * 50)
    before = {name: (sessions / f"{name}.jsonl").read_bytes() for name in cases}

    clean_sessions(is_deleting=False, now=NOW)
    assert cleaned_names(sessions, before) == set()
    clean_sessions(is_deleting=True, now=NOW)
    assert cleaned_names(sessions, before) == {"analysed-agent", "old-user"}


def test_an_analysis_that_did_not_judge_tool_calls_frees_nothing(sessions: Path, tmp_path: Path) -> None:
    write_report(tmp_path, "# Round\n\n## Findings\n")
    SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").calls("a").gets("a", "output")

    assert clean_sessions(is_deleting=True, now=NOW) == []


def test_a_session_the_analysis_could_not_explain_stays_whole(sessions: Path, tmp_path: Path) -> None:
    session_id = "3917e477-8d76-4897-8b59-a4693f8eee4a"
    write_report(tmp_path, f"# Round\n\n## Tool calls\n\nKept: {session_id}\n\n## Findings\n")
    for name in (session_id, "explained"):
        SessionFile(sessions / f"{name}.jsonl", LAST_WEEK).named("coder:1").calls("a").gets("a", "output")

    clean_sessions(is_deleting=True, now=NOW)

    assert REMOVED_TEXT in (sessions / "explained.jsonl").read_text()
    assert REMOVED_TEXT not in (sessions / f"{session_id}.jsonl").read_text()


@pytest.mark.usefixtures("analysis")
def test_a_session_of_open_work_stays_whole(sessions: Path) -> None:
    wave, task, workspace = (f"{digit * 8}-0000-0000-0000-000000000000" for digit in "123")
    names = {
        "wave": f"orchestrator:{wave}",
        "task": f"coder:{task}",
        "workspace": f"reviewer:{workspace}",
        "plan": "architect:some/plan",
        "ended": "coder:44444444-0000-0000-0000-000000000000",
    }
    for file_name, name in names.items():
        SessionFile(sessions / f"{file_name}.jsonl", LAST_WEEK).named(name).calls("a").gets("a", "output")
    of_open_wave = SessionFile(sessions / wave / "coder.jsonl", LAST_WEEK).named("coder:done").calls("a").gets("a", "output")

    clean_sessions(is_deleting=True, now=NOW, open_work=frozenset({wave, task, workspace}))

    assert {name for name in names if REMOVED_TEXT in (sessions / f"{name}.jsonl").read_text()} == {"ended"}
    assert REMOVED_TEXT not in of_open_wave.path.read_text()


def test_open_work_is_what_the_factory_has_not_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    waves = {"waveRows": [{"id": "wave"}], "workspaces": [{"id": "workspace"}], "unknown": [{"id": "unreadable"}]}
    tasks = [
        {"id": "asks", "sessionId": "asking-session", "state": "waiting_answer"},
        {"id": "landed", "sessionId": "landed-session", "state": "done"},
    ]

    async def factory_call(action: str, params: dict[str, object]) -> dict[str, object]:
        if action == "waves.list":
            return waves
        # As the factory answers: its short rows leave the session out.
        left_out = {"sessionId"} if params.get("rows") else set()
        return {"tasks": [{name: value for name, value in task.items() if name not in left_out} for task in tasks]}

    monkeypatch.setattr(session_cleanup, "factory_call", factory_call)

    open_work = asyncio.run(session_cleanup.ask_open_work())
    assert open_work == {"wave", "workspace", "unreadable", "asks", "asking-session"}


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("Fixed (src/wave/review.ts, t11-t13).", "Fixed (src/wave/review.ts)."),
        ("Read in full t11, t12,t3,t11-t13", "Read in full"),
        ("## Load (t11,t12, 10:47)", "## Load (10:47)"),
        ("- t11: the port is 80 (t12: tests pass)", "- the port is 80 (tests pass)"),
        ("Checked (see t3), as in t12 [ref t11]", "Checked, as in"),
        ("The t3 fork of t99, file-t11.log", "The t3 fork of t99, file-t11.log"),
    ],
)
def test_a_cleaned_summary_names_no_removed_output(sessions: Path, summary: str, expected: str) -> None:
    session = SessionFile(sessions / "s.jsonl", LONG_AGO)
    for call, ref in (("a", "t11"), ("b", "t12"), ("c", "t13"), ("d", "t3")):
        session.calls(call).gets(call, "output").prunes(call, ref, "output", summary)

    clean_sessions(is_deleting=True, now=NOW)

    summaries = [entry["content"] for entry in session.entries() if entry.get("customType") == "context-prune-summary"]
    assert summaries == [expected] * 4


def test_a_cleaned_session_keeps_its_talk_tree_and_summaries(sessions: Path) -> None:
    session = (
        SessionFile(sessions / "s.jsonl", LONG_AGO)
        .calls("a", command="c" * 900, path="/x")
        .gets("a", "secret output", details={"diff": "secret output"})
    )
    session.prunes("a", "t1", "secret output", "[pruned t1-t3]\nThe port is 80 (t1, t2-t3).").says("Done")
    before = session.entries()

    cleaned = clean_sessions(is_deleting=True, now=NOW)

    after = session.entries()
    assert "secret output" not in session.path.read_text()
    assert [entry["type"] for entry in after] == [entry["type"] for entry in before]
    assert (after[0], after[-1]) == (before[0] | {CLEANED_AT: NOW.isoformat()}, before[-1])
    assert after[1]["message"]["content"][0]["arguments"] == {"command": "c" * 200 + "…", "path": "/x"}
    assert after[1]["message"]["usage"] == USAGE
    assert after[3]["data"]["toolCalls"][0]["toolCallId"] == "a"
    assert after[4]["content"] == "The port is 80."
    assert session.path.stat().st_mtime == LONG_AGO.timestamp()
    assert cleaned == [CleanedSession("user", cleaned[0].bytes_before, session.path.stat().st_size)]
    assert clean_sessions(is_deleting=True, now=NOW) == []


@pytest.mark.usefixtures("analysis")
def test_a_failure_stays_readable_until_its_session_is_long_idle(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1")
    session.calls("a").gets("a", "the cause", is_error=True).calls("b").gets("b", "fine")

    clean_sessions(is_deleting=True, now=NOW)
    assert "the cause" in session.path.read_text()
    clean_sessions(is_deleting=True, now=NOW + timedelta(days=30))
    assert "the cause" not in session.path.read_text()


@pytest.mark.usefixtures("analysis")
def test_a_failed_call_of_a_script_keeps_its_cause_as_long_as_other_failures(sessions: Path) -> None:
    nested = {"id": "a/1", "name": "bash", "status": "error", "arguments": {}, "error": "cause " * 100}
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").calls("a", "codemode")
    session.gets("a", "ok", nestedCalls={"calls": [nested], "complete": True})

    clean_sessions(is_deleting=True, now=NOW)
    assert nested["error"] in session.path.read_text()
    clean_sessions(is_deleting=True, now=NOW + timedelta(days=30))
    assert nested["error"] not in session.path.read_text()


@pytest.mark.usefixtures("analysis")
def test_recording_a_cleaned_session_again_keeps_the_rows_of_its_failures(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").calls("long", command="c" * 900).gets("long", "ok")
    session.calls("failed", command="ls").gets("failed", "no", is_error=True).calls("fixed").gets("fixed", "ok")
    record_tool_calls(is_full=True)
    before = recorded_calls()

    clean_sessions(is_deleting=True, now=NOW)
    session.resumed().calls("later").gets("later", "ok")
    record_tool_calls(is_full=True)

    after = recorded_calls()
    assert after.pop("later")["outcome"] == "ok"
    assert after == before


@pytest.mark.usefixtures("analysis")
def test_a_failure_that_ends_a_cleaned_session_stays_a_repeat(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").calls("ok", command="c" * 900).gets("ok", "ok")
    session.calls("failed", command="c" * 900).gets("failed", "no", is_error=True)
    record_tool_calls(is_full=True)
    before = recorded_calls()

    clean_sessions(is_deleting=True, now=NOW)
    record_tool_calls(is_full=True)

    assert before["failed"]["isRepeat"]
    assert recorded_calls() == before


@pytest.mark.usefixtures("analysis")
def test_a_call_without_a_result_keeps_its_row_after_cleaning(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").calls("a").gets("a", "ok")
    session.calls("killed", "write", content="c" * 10_000)
    record_tool_calls(is_full=True)
    before = recorded_calls()

    clean_sessions(is_deleting=True, now=NOW)
    record_tool_calls(is_full=True)

    assert recorded_calls() == before


def test_a_resumed_session_completes_the_row_of_a_call_that_then_fails(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LONG_AGO).calls("a").gets("a", "ok")
    clean_sessions(is_deleting=True, now=NOW)
    session.resumed().calls("b")
    record_tool_calls(is_full=True)
    assert recorded_calls()["b"]["outcome"] == "no_result"

    session.gets("b", "x" * 4000, is_error=True).says("1").says("2")
    record_tool_calls(is_full=True)

    row = recorded_calls()["b"]
    assert (row["outcome"], row["resultTokens"], row["requestsInContext"]) == ("error", 1000, 2)


@pytest.mark.usefixtures("analysis")
def test_output_of_background_jobs_and_scripts_goes_once_its_session_is_long_idle(sessions: Path) -> None:
    output = "output " * 100
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").background_job_ends(output).script_stores(output)

    clean_sessions(is_deleting=True, now=NOW)
    assert session.path.read_text().count(output) == 3
    clean_sessions(is_deleting=True, now=NOW + timedelta(days=30))
    assert output not in session.path.read_text()
    assert clean_sessions(is_deleting=True, now=NOW + timedelta(days=30)) == []


@pytest.mark.usefixtures("analysis")
def test_cleaning_completes_the_row_of_a_call_recorded_before_its_result(sessions: Path) -> None:
    session = SessionFile(sessions / "s.jsonl", LAST_WEEK).named("coder:1").calls("a")
    record_tool_calls(is_full=True)
    assert recorded_calls()["a"]["outcome"] == "no_result"
    session.gets("a", "x" * 4000).says("1").says("2")

    clean_sessions(is_deleting=True, now=NOW)

    row = recorded_calls()["a"]
    assert (row["outcome"], row["resultTokens"], row["requestsInContext"]) == ("ok", 1000, 2)


def test_cleaning_records_a_call_first_and_recording_again_keeps_it(sessions: Path) -> None:
    SessionFile(sessions / "s.jsonl", LONG_AGO).calls("a", command="ls").gets("a", "x" * 400, is_error=True)

    clean_sessions(is_deleting=True, now=NOW)
    record_tool_calls(is_full=True)

    assert recorded_calls()["a"]["resultTokens"] == 100
    texts = scan(TOOL_CALL_TEXTS).collect().to_dicts()
    assert [(text["arguments"], text["failure"]) for text in texts] == [('{"command": "ls"}', "x" * 400)]
    assert REMOVED_TEXT not in str(texts)


WAVE, TASK, TASK_SESSION, WORKSPACE = (f"{digit * 8}-0000-4000-8000-000000000000" for digit in "abcd")


@pytest.fixture(name="factory_records")
def factory_records_fixture(tmp_path: Path) -> None:
    """A wave of a plan with one task, and a workspace. The wave's orchestrator has the wave's id as its session."""

    def write(path: str, *records: dict) -> None:
        file = tmp_path / "pi/factory" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records))

    def agent(role: str, session: str, kind: str, caller: str) -> dict:
        return {"handle": f"{role}:{caller}", "role": role, "caller": {"kind": kind, "id": caller}, "session": {"id": session}}

    def launch(role: str, worked_for: str, session: str, at: str, release: str) -> dict:
        names = {"agent": f"{role}:{worked_for}", "role": role, "session": session}
        return {"fact": "launch", "at": at, **names, "wave": WAVE, "plan": "repo/plan", "release": release}

    write("agents/wave.jsonl", agent("orchestrator", WAVE, "wave", WAVE))
    write("agents/task.jsonl", agent("coder", TASK_SESSION, "task", TASK))
    task = {"id": TASK, "sessionId": TASK_SESSION, "branch": "feat-x", "wave": WAVE, "plan": "repo/plan", "origin": "user-session"}
    write(f"tasks/{TASK}.json", task)
    write(f"waves/{WAVE}/wave.jsonl", {"seq": 1, "data": {"id": WAVE, "plan": "repo/plan", "origin": "user-session"}})
    write(f"workspaces/{WORKSPACE}.json", {"id": WORKSPACE, "thread": "thread-session"})
    write(
        f"run-facts/waves/{WAVE}.jsonl",
        launch("orchestrator", WAVE, WAVE, "2026-03-01T00:00:00Z", "of-orchestrator"),
        launch("coder", TASK, TASK_SESSION, "2026-03-02T00:00:00Z", "first"),
        launch("coder", TASK, TASK_SESSION, (NOW + timedelta(minutes=1)).isoformat(), "second"),
    )


def links_of(call: str) -> tuple[object, ...]:
    columns = ("supervisorType", "supervisorId", "originSession", "wave", "plan", "workspace", "launchRelease")
    row = scan(TOOL_CALLS).collect().row(by_predicate=pl.col("call") == call, named=True)
    return tuple(row[column] for column in columns)


OF_TASK = ("task", TASK, "user-session", WAVE, "repo/plan", None)


@pytest.mark.usefixtures("factory_records")
@pytest.mark.parametrize(
    ("folder", "name", "expected"),
    [
        (f"/waves/{WAVE}/sessions/{TASK_SESSION}.cwd", None, (*OF_TASK, "first")),
        ("/", f"coder:{TASK}", (*OF_TASK, "first")),
        ("/worktrees/feat-x", None, (*OF_TASK, None)),
        ("/", f"orchestrator:{WAVE}", ("wave", WAVE, "user-session", WAVE, "repo/plan", None, "of-orchestrator")),
        ("/", f"reviewer:{WAVE}", ("wave", WAVE, "user-session", WAVE, "repo/plan", None, None)),
        ("/", f"reviewer:{WORKSPACE}", ("workspace", WORKSPACE, "thread-session", None, None, WORKSPACE, None)),
        ("/", "reviewer:unknown", (None,) * 7),
    ],
)
def test_a_call_is_linked_to_what_its_agent_worked_for(
    sessions: Path, folder: str, name: str | None, expected: tuple[object, ...]
) -> None:
    session = SessionFile(sessions / "pi-id.jsonl", LAST_WEEK, folder)
    if name is None:
        session.works_on_a_factory_task()
    else:
        session.named(name)
    session.calls("a").gets("a", "ok")
    record_tool_calls(is_full=True)
    assert links_of("a") == expected


@pytest.mark.usefixtures("factory_records")
def test_a_call_of_the_user_is_linked_to_nothing(sessions: Path) -> None:
    SessionFile(sessions / f"{TASK_SESSION}.jsonl", LAST_WEEK).calls("a").gets("a", "ok")
    record_tool_calls(is_full=True)
    assert links_of("a") == (None,) * 7


@pytest.mark.usefixtures("factory_records")
def test_a_resumed_agent_has_the_release_of_each_call(sessions: Path) -> None:
    session = SessionFile(sessions / "pi-id.jsonl", LAST_WEEK).named(f"coder:{TASK}").calls("a").gets("a", "ok")
    session.resumed().calls("b").gets("b", "ok")
    record_tool_calls(is_full=True)
    assert (links_of("a")[-1], links_of("b")[-1]) == ("first", "second")


@pytest.mark.usefixtures("factory_records", "analysis")
def test_a_cleaned_session_keeps_its_links(sessions: Path) -> None:
    SessionFile(sessions / "pi-id.jsonl", LAST_WEEK).named(f"coder:{TASK}").calls("a").gets("a", "x" * 900)
    assert len(clean_sessions(is_deleting=True, now=NOW)) == 1
    record_tool_calls(is_full=True)
    assert links_of("a") == (*OF_TASK, "first")


@pytest.mark.usefixtures("factory_records")
def test_damaged_factory_records_cost_only_their_own_links(sessions: Path, tmp_path: Path) -> None:
    factory_folder = tmp_path / "pi/factory"
    with (factory_folder / "agents/task.jsonl").open("a") as file:
        file.write('{"handle":"coder{"handle":"coder:x"}\n[]\n')
    (factory_folder / "tasks/torn.json").write_text('{"id":')
    (factory_folder / "tasks/removed.json").symlink_to(tmp_path / "gone.json")
    SessionFile(sessions / "pi-id.jsonl", LAST_WEEK).named(f"coder:{TASK}").calls("a").gets("a", "ok")
    record_tool_calls(is_full=False)
    assert links_of("a") == (*OF_TASK, "first")


@pytest.mark.usefixtures("factory_records")
def test_a_review_gets_the_thread_its_workspace_names_only_later(sessions: Path, tmp_path: Path) -> None:
    workspace = tmp_path / f"pi/factory/workspaces/{WORKSPACE}.json"
    workspace.write_text(json.dumps({"id": WORKSPACE}))
    SessionFile(sessions / "pi-id.jsonl", LAST_WEEK).named(f"reviewer:{WORKSPACE}").calls("a").gets("a", "ok")
    record_tool_calls(is_full=False)
    assert links_of("a")[2] is None

    workspace.write_text(json.dumps({"id": WORKSPACE, "thread": "thread-session"}))
    assert (record_tool_calls(is_full=False), record_tool_calls(is_full=False)) == (1, 0)
    assert links_of("a")[2] == "thread-session"


def test_new_columns_have_every_session_read_again(sessions: Path, tmp_path: Path) -> None:
    SessionFile(sessions / "old.jsonl", LONG_AGO).calls("a").gets("a", "ok")
    assert (record_tool_calls(is_full=False), record_tool_calls(is_full=False)) == (1, 0)
    last_recording = tmp_path / "records" / LAST_RECORDING_FILE
    last_recording.write_text(json.dumps({"startedAt": json.loads(last_recording.read_text())["startedAt"]}))
    assert record_tool_calls(is_full=False) == 1
