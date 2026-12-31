"""`python -m perf.session_cleanup [--delete]` removes old tool output from Pi's session files; without the flag it only counts.

Two rules decide by when a session last changed:

- A session of the factory's agents: before the newest factory analysis that judged tool calls, a report in
  `perf/reports/factory/` with the heading `## Tool calls`. Its failed calls keep their output. It stays whole when
  - its id stands in that section of any report: the analysis could not explain it
  - it belongs to a wave, task or workspace the factory still has open: the agent may go on with what it read
  - an architect ran it: a plan may give it another turn long after
- Any session: at least `MAX_IDLE` ago. Failed calls lose their output too, and so do background jobs and what scripts stored

What a cleaned session keeps: all messages and reasoning, its tree, the name, short arguments and success of every call,
and the summaries of pruned output without their refs. It still opens, resumes and counts its usage as before.
Every call is stored in the tables of `perf.tool_calls` before its output goes, and the session's header then tells
when that was.
"""

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from perf.session_links import FactoryLinks
from perf.tool_calls import (
    CLEANED_AT,
    REMOVED_TEXT,
    Entry,
    UnreadableSession,
    factory_role,
    load_factory_links,
    read_entries,
    read_session,
    session_files,
    store_calls,
    unprocessed,
)

# The app's packages lie in `src/`, which `python -m` from the root does not search.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from lib.factory_client.factory_cli import factory_call  # noqa: E402

MAX_IDLE = timedelta(days=30)
MAX_KEPT_ARGUMENT_CHARACTERS = 200
ENDED_TASK_STATES = ("done", "cancelled")
REPORTS_FOLDER = Path(__file__).parent / "reports" / "factory"
REPORT_NAME = re.compile(r"(\d{4}-\d{2}-\d{2}-\d{4})-analysis\.md")
TOOL_CALLS_SECTION = re.compile(r"^## Tool calls\n(.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
UUID = re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b")

_REF = r"t\d+(?:\s*[-\u2013]\s*t?\d+)?"
_REFS = rf"{_REF}(?:\s*(?:,|/|\+|&|and)\s*{_REF})*"
_BRACKETS = re.compile(r"(?P<space> ?)(?P<opening>[(\[])(?P<items>[^()\[\]\n]*)[)\]]")
_REFS_ITEM = re.compile(rf"(?:^|[,;])\s*(?:see |refs? )?(?P<refs>{_REFS})\s*(?=[,;]|$)")
# No part of a name such as `file-t1.log`, `t3code` or `@t3/x`.
_BARE_REFS = re.compile(rf"(?P<before>[ \t]*)(?<![\w./@`'-])(?P<refs>{_REFS})(?![\w/`'-]|\.\w)(?P<after>:?[ \t]*)")
_ITEM_STARTS = ("", "\n", "(", "[", "-", "*")
_PRUNED_HEADER = re.compile(rf"^\[pruned {_REF}(?:\s*,\s*{_REF})*\]\n?", re.MULTILINE)
_REFS_FOOTER = re.compile(r"\n*(?:---\n)?\*\*Summarized tool refs\*\*:.*\n(?:Use `context_tree_query`.*)?")


@dataclass(frozen=True)
class ToolAnalysis:
    """What the factory's analyses tell of tool calls."""

    judged_until: datetime | None
    """When the newest one began, None without one."""
    unexplained_sessions: frozenset[str]


@dataclass(frozen=True)
class CleanedSession:
    """What cleaning one session did or would do."""

    role: str
    bytes_before: int
    bytes_after: int


def clean_sessions(
    analysis: ToolAnalysis, open_work: frozenset[str], is_deleting: bool, now: datetime, failures: list[Exception]
) -> list[CleanedSession]:
    """Clean every session a rule applies to and return those that had anything to remove.

    A session that cannot be processed stays as it is and adds to `failures`; the others still have their turn.
    """
    factory_links = load_factory_links()
    cleaned: list[CleanedSession] = []
    for path in session_files():
        try:
            session = _clean_session(path, analysis, open_work, factory_links, now, is_deleting)
        except FileNotFoundError:
            continue  # Deleted since it was listed.
        except UnreadableSession as error:
            print(f"Left a session as it is: {error}")
        except Exception as failure:
            failures.append(unprocessed(path, failure))
        else:
            if session is not None:
                cleaned.append(session)
    return cleaned


async def ask_open_work() -> frozenset[str]:
    """Ask the factory for the ids of all it has not ended: waves, tasks with their sessions, and workspaces."""
    parts = ["waveRows", "workspaces", "unknown"]  # unknown: waves it cannot read, which may be open
    waves = await factory_call("waves.list", {"open": True, "all": True, "parts": parts})
    tasks = await factory_call("tasks.list", {})  # Its short `rows` leave the session out.
    open_tasks = [task for task in tasks["tasks"] if task["state"] not in ENDED_TASK_STATES]
    ids = {row["id"] for part in parts for row in waves[part]}
    return frozenset(ids | {task[name] for task in open_tasks for name in ("id", "sessionId")})


def read_tool_analysis() -> ToolAnalysis:
    """Read what the reports of the factory's rounds say of tool calls."""
    begun_at: list[datetime] = []
    unexplained: set[str] = set()
    for path in REPORTS_FOLDER.glob("*.md"):
        name = REPORT_NAME.fullmatch(path.name)
        section = TOOL_CALLS_SECTION.search(path.read_text())
        if name is None or section is None:
            continue
        begun_at.append(datetime.strptime(name[1], "%Y-%m-%d-%H%M").astimezone(UTC))  # The names carry local time.
        unexplained.update(UUID.findall(section[1]))
    return ToolAnalysis(max(begun_at, default=None), frozenset(unexplained))


def without_tool_output(entries: list[Entry], keeps_failures: bool) -> list[Entry]:
    """Return the entries without the output and long arguments of tool calls; every entry keeps its place and ids."""
    kept_calls = _failed_calls(entries) if keeps_failures else set()
    refs = _pruned_refs(entries)
    cleaned = [_cleaned_entry(entry, kept_calls, refs) for entry in entries]
    return cleaned if keeps_failures else [_without_extension_output(entry) for entry in cleaned]


def _clean_session(
    path: Path,
    analysis: ToolAnalysis,
    open_work: frozenset[str],
    factory_links: FactoryLinks,
    now: datetime,
    is_deleting: bool,
) -> CleanedSession | None:
    stat_before = path.stat()
    changed_at = datetime.fromtimestamp(stat_before.st_mtime, UTC)
    is_long_idle = changed_at < now - MAX_IDLE
    is_analysed = analysis.judged_until is not None and changed_at < analysis.judged_until
    if not is_long_idle and not is_analysed:
        return None
    entries = read_entries(path)
    if entries is None:
        return None
    agent = factory_role(path, entries)
    if not is_long_idle:
        is_unexplained = entries[0]["id"] in analysis.unexplained_sessions
        if agent is None or agent[0] == "architect" or is_unexplained or _is_of_open_work(path, entries, agent[1], open_work):
            return None

    cleaned_entries = without_tool_output(entries, keeps_failures=not is_long_idle)
    if cleaned_entries == entries:
        return None
    header = cleaned_entries[0] | {CLEANED_AT: now.isoformat()}
    content = b"".join(_line(entry) for entry in [header, *cleaned_entries[1:]])
    if is_deleting:
        session = read_session(path, entries, factory_links)
        store_calls(session.before_cleanup, is_only_missing=True)
        store_calls(session.others)
        if not _replace_unchanged(path, content, stat_before):
            print(f"Left a session as it is: {path} changed meanwhile")
            return None
    return CleanedSession(agent[0] if agent else "user", stat_before.st_size, len(content))


def _is_of_open_work(path: Path, entries: list[Entry], worked_for: str | None, open_work: frozenset[str]) -> bool:
    """The agents of a wave name it in the path of their session or of the folder they work in."""
    places = f"{path} {entries[0].get('cwd')}"
    return not open_work.isdisjoint({entries[0]["id"], worked_for, *UUID.findall(places)})


def _failed_calls(entries: list[Entry]) -> set[str]:
    """Return the ids of the failed calls, those made by a script included."""
    messages = [entry["message"] for entry in entries if entry["type"] == "message"]
    results = [message for message in messages if message["role"] == "toolResult"]
    failed_calls = {result["toolCallId"] for result in results if result.get("isError")}
    nested_calls = [call for result in results for call in (result.get("nestedCalls") or {}).get("calls", [])]
    return failed_calls | {call["id"] for call in nested_calls if call.get("status") != "ok"}


def _pruned_refs(entries: list[Entry]) -> set[str]:
    summaries = [entry for entry in entries if entry.get("customType") == "context-prune-summary"]
    return {ref["shortId"] for entry in summaries for ref in (entry.get("details") or {}).get("toolCallRefs") or []}


def _cleaned_entry(entry: Entry, kept_calls: set[str], refs: set[str]) -> Entry:
    match entry.get("customType"):
        case "context-prune-index":
            return entry | {"data": _cleaned_prune_index(entry["data"], kept_calls)}
        case "context-prune-summary":
            return entry | {"content": _without_refs(entry["content"], refs)}
        case "tool_execution_start":
            return entry | {"data": entry["data"] | {"args": _shortened(entry["data"].get("args"))}}
    if entry["type"] != "message":
        return entry
    message = entry["message"]
    if message["role"] == "assistant":
        return entry | {"message": _cleaned_request(message, kept_calls)}
    if message["role"] == "toolResult" and message["toolCallId"] not in kept_calls:
        return entry | {"message": _cleaned_result(message, kept_calls)}
    return entry


def _without_extension_output(entry: Entry) -> Entry:
    """Empty what no call id leads to: the results of background jobs and what scripts stored."""
    match entry.get("customType"):
        case "async-result":
            kept = {name: value for name, value in entry.items() if name != "details"}
            return kept | {"content": REMOVED_TEXT}
        case "codemode-store":
            return entry | {"data": _shortened(entry["data"])}
    return entry


def _cleaned_request(message: Entry, kept_calls: set[str]) -> Entry:
    if not isinstance(message["content"], list):
        return message
    content = [
        part | {"arguments": _shortened(part.get("arguments"))}
        if part.get("type") == "toolCall" and part["id"] not in kept_calls
        else part
        for part in message["content"]
    ]
    return message | {"content": content}


def _cleaned_result(message: Entry, kept_calls: set[str]) -> Entry:
    """Drop what the tool answered, also the copies in `details` that only the interface reads."""
    cleaned = {name: value for name, value in message.items() if name != "details"}
    cleaned["content"] = [{"type": "text", "text": REMOVED_TEXT}]
    if cleaned.get("nestedCalls"):
        nested_calls = cleaned["nestedCalls"]["calls"]
        kept = [call if call["id"] in kept_calls else _shortened(call) for call in nested_calls]
        cleaned["nestedCalls"] = cleaned["nestedCalls"] | {"calls": kept}
    return cleaned


def _cleaned_prune_index(data: Entry, kept_calls: set[str]) -> Entry:
    """Empty the copies of pruned results; pi-context-prune keeps a result out of the context only while it has one."""
    tool_calls = [
        call if call["toolCallId"] in kept_calls else call | {"resultText": REMOVED_TEXT, "args": _shortened(call.get("args"))}
        for call in data["toolCalls"]
    ]
    return data | {"toolCalls": tool_calls}


def _without_refs(summary: str | list[Entry], refs: set[str]) -> str | list[Entry]:
    """Take the session's refs out of a summary: an agent would look up what is no longer there.

    A single ref of one digit stays in running text: there `t3` may as well be a name.
    """
    if not isinstance(summary, str):
        return summary

    def is_known(found: re.Match[str]) -> bool:
        return not refs.isdisjoint(re.findall(r"t\d+", found["refs"]))

    def cleaned_brackets(found: re.Match[str]) -> str:
        items = _REFS_ITEM.sub(lambda item: "" if is_known(item) else item[0], found["items"])
        if items == found["items"]:
            return found[0]
        items = items.lstrip(",; ")
        return f"{found['space']}{found['opening']}{items}{found[0][-1]}" if items else ""

    def cleaned_text(found: re.Match[str]) -> str:
        is_ambiguous = re.fullmatch(r"t\d", found["refs"]) is not None
        if is_ambiguous or not is_known(found):
            return found[0]
        is_item_start = found.string[: found.start()].rstrip(" \t")[-1:] in _ITEM_STARTS
        return found["before"] if is_item_start else found["after"]

    for pattern in (_REFS_FOOTER, _PRUNED_HEADER):
        summary = pattern.sub("", summary)
    return _BARE_REFS.sub(cleaned_text, _BRACKETS.sub(cleaned_brackets, summary))


def _shortened(value: object) -> object:
    """Cut every long text within `value`, so paths, flags and short commands stay."""
    if isinstance(value, dict):
        return {name: _shortened(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_shortened(item) for item in value]
    if isinstance(value, str) and len(value) > MAX_KEPT_ARGUMENT_CHARACTERS:
        return value[:MAX_KEPT_ARGUMENT_CHARACTERS] + "…"
    return value


def _line(entry: Entry) -> bytes:
    try:
        return json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    except UnicodeEncodeError:  # Half of a surrogate pair is valid in a file only as an escape.
        return json.dumps(entry, separators=(",", ":")).encode() + b"\n"


def _replace_unchanged(path: Path, content: bytes, stat_before: os.stat_result) -> bool:
    """Put `content` in place of the file, with its mode and times; False when the file changed since `stat_before`."""
    # Its suffix keeps readers of the folder from taking it for a session.
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".cleaning")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.chmod(stat_before.st_mode)
        # The rules, and the lists of sessions, go by when the conversation last changed.
        os.utime(temporary_path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
        stat_now = path.stat()
        is_unchanged = (stat_now.st_ino, stat_now.st_size, stat_now.st_mtime_ns) == (
            stat_before.st_ino,
            stat_before.st_size,
            stat_before.st_mtime_ns,
        )
        if is_unchanged:
            temporary_path.replace(path)
        return is_unchanged
    finally:
        temporary_path.unlink(missing_ok=True)


def _print_report(cleaned: list[CleanedSession], analysis: ToolAnalysis, is_deleting: bool) -> None:
    if analysis.judged_until is None:
        print("No factory analysis has judged tool calls yet: only sessions idle for 30 days count")
    else:
        print(f"Factory agents: sessions that ended before the analysis of {analysis.judged_until:%Y-%m-%d %H:%M} UTC")
        print(f"Kept for an unexplained oddity: {len(analysis.unexplained_sessions)} sessions named in a report")
    sessions_of_role = defaultdict(list)
    for session in cleaned:
        sessions_of_role[session.role].append(session)
    for role, sessions in sorted(sessions_of_role.items()):
        print(f"{role}: {_sizes(sessions)}")
    print(f"{'Cleaned' if is_deleting else 'Would clean'} {_sizes(cleaned)}")


def _sizes(sessions: list[CleanedSession]) -> str:
    before = sum(session.bytes_before for session in sessions) / 1e6
    after = sum(session.bytes_after for session in sessions) / 1e6
    return f"{len(sessions)} sessions, {before:.1f} MB to {after:.1f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove old tool output from Pi's session files.")
    parser.add_argument("--delete", action="store_true", help="remove it for good instead of only counting")
    is_deleting = parser.parse_args().delete
    analysis = read_tool_analysis()
    # Without an analysis no rule asks what is open.
    open_work = asyncio.run(ask_open_work()) if analysis.judged_until is not None else frozenset()
    failures: list[Exception] = []
    _print_report(clean_sessions(analysis, open_work, is_deleting, datetime.now(UTC), failures), analysis, is_deleting)
    if failures:
        raise ExceptionGroup("Some sessions could not be cleaned and stay as they are", failures)


if __name__ == "__main__":
    main()
