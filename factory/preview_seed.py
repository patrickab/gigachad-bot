"""Fills a claimed app before its processes start, so that a UI check finds a repository, a document and an agent thread.

- An `on_claim` step of `factory.yaml`: runs in the slot's checkout with the preview's environment, on an empty database
  without a schema. It runs at every claim, so it calls no model and no network
- Afterwards the login `GIGACHAD_DEV_USER` has a mounted git repository, a Markdown document in the project of that
  repository, and a stored thread with tool calls that works in the repository
- Writes only into the preview's database, its data folder and its engine folder. HOME and the state folder are the
  owner's: the thread is owned through `ThreadOwners.adopt`, as `register` would append to the owner's record of threads,
  and git runs without the owner's settings
- The session file follows Pi's format as `packages/harness-bridge/src/pi/sessionFile.ts` reads it; the engine lists
  every session file it finds when it starts
- A failed run needs no repair: the next claim or refresh starts it on fresh data
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from difflib import unified_diff
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from psycopg_pool import ConnectionPool

from lib.content import document_service
from lib.content.chat_store import ChatStore
from lib.content.document_service import DocumentScope
from lib.content.project_rename import PostgresProjectRenamer
from lib.content.project_store import ProjectStore
from lib.foundation.git import git_text
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_roots_repository import PostgresFileRootRepository
from lib.storage.changes import UserScope
from lib.storage.db_schema import upgrade
from lib.storage.identity_store import resolve_user
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.postgres_pool import get_postgres_pool
from lib.threads import repository_index
from lib.threads.thread_owners import ThreadOwners

type JsonObject = dict[str, object]

REPOSITORY_NAME = "sample-repository"
README = """# Temperature converter

Converts temperatures between units. Run the tests with `python3 -m unittest`.
"""
CONVERTER = """def celsius_to_fahrenheit(celsius: float) -> float:
    return celsius * 9 / 5 + 32
"""
KELVIN_FUNCTION = """

def celsius_to_kelvin(celsius: float) -> float:
    return celsius + 273.15
"""
CONVERTER_TEST = """import unittest

from converter import celsius_to_fahrenheit


class ConverterTest(unittest.TestCase):
    def test_boiling_point(self) -> None:
        self.assertEqual(celsius_to_fahrenheit(100), 212)
"""
COMMITTED_FILES = {"README.md": README, "converter.py": CONVERTER, "test_converter.py": CONVERTER_TEST}

DOCUMENT_NAME = "Sample document.md"
DOCUMENT = """# Sample document

A Markdown document of the sample repository's project.

| Celsius | Fahrenheit |
| --- | --- |
| 0 | 32 |
| 100 | 212 |

- [x] Convert to Fahrenheit
- [ ] Convert to Kelvin
"""

THREAD_TITLE = "Add a Kelvin conversion"
MODEL = {"api": "anthropic-messages", "provider": "anthropic", "model": "claude-sonnet-5-6"}
NO_USAGE = {
    "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
}

# Git would read the owner's hooks, signing key and identity.
GIT_WITHOUT_OWNER_SETTINGS = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Preview",
    "GIT_AUTHOR_EMAIL": "preview@example.test",
    "GIT_COMMITTER_NAME": "Preview",
    "GIT_COMMITTER_EMAIL": "preview@example.test",
}


@dataclass(frozen=True, kw_only=True)
class PreviewTarget:
    """What the preview's environment names: where to write, and for which login."""

    database_url: str
    data_folder: Path
    login: str
    engine_folder: Path


@dataclass
class SessionFile:
    """A Pi session under construction: every entry follows the one before it, a second later."""

    working_directory: Path
    started_at: datetime
    thread_id: str = field(default_factory=lambda: str(uuid4()))
    entries: list[JsonObject] = field(default_factory=list)

    def add_entry(self, entry_type: str, **content: object) -> None:
        parent_id = self.entries[-1]["id"] if self.entries else None
        entry_id = f"{len(self.entries) + 1:08x}"
        timestamp = _iso_timestamp(self._next_time())
        self.entries.append({"type": entry_type, "id": entry_id, "parentId": parent_id, "timestamp": timestamp, **content})

    def add_user_message(self, text: str) -> None:
        self._add_message("user", [_text_block(text)])

    def add_answer(self, text: str) -> None:
        self._add_message("assistant", [_text_block(text)], **MODEL, usage=NO_USAGE, stopReason="stop")

    def add_tool_call(self, tool: str, arguments: JsonObject, output: str, details: JsonObject | None = None) -> None:
        """Add the assistant's call of *tool* and its result; *details* is what the tool records beside its output."""
        call_id = f"call_{len(self.entries)}"
        call = {"type": "toolCall", "id": call_id, "name": tool, "arguments": arguments}
        self._add_message("assistant", [call], **MODEL, usage=NO_USAGE, stopReason="toolUse")
        recorded = {} if details is None else {"details": details}
        self._add_message("toolResult", [_text_block(output)], toolCallId=call_id, toolName=tool, isError=False, **recorded)

    def write(self, sessions_folder: Path) -> None:
        """Write the session where Pi keeps the sessions of its working directory."""
        started_at = _iso_timestamp(self.started_at)
        header = {
            "type": "session", "version": 3, "id": self.thread_id, "timestamp": started_at, "cwd": str(self.working_directory),
        }
        workspace_folder = re.sub(r"[/\\:]", "-", str(self.working_directory).removeprefix("/"))
        file_name = f"{re.sub(r'[:.]', '-', started_at)}_{self.thread_id}.jsonl"
        path = sessions_folder / f"--{workspace_folder}--" / file_name
        path.parent.mkdir(parents=True)
        path.write_text("".join(f"{json.dumps(line)}\n" for line in [header, *self.entries]))

    def _next_time(self) -> datetime:
        return self.started_at + timedelta(seconds=len(self.entries) + 1)

    def _add_message(self, role: str, content: list[JsonObject], **fields: object) -> None:
        timestamp_ms = int(self._next_time().timestamp() * 1000)
        self.add_entry("message", message={"role": role, "content": content, **fields, "timestamp": timestamp_ms})


def _text_block(text: str) -> JsonObject:
    return {"type": "text", "text": text}


def _iso_timestamp(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_target() -> PreviewTarget:
    """The preview named by the environment; exits with a message when a variable is missing."""
    names = ("GIGACHAD_DATABASE_URL", "GIGACHAD_BASE_DIR", "GIGACHAD_DEV_USER", "GIGACHAD_ENGINE_DIR")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        sys.exit(f"The preview seed needs {', '.join(missing)} in its environment")
    return PreviewTarget(
        database_url=os.environ["GIGACHAD_DATABASE_URL"],
        data_folder=Path(os.environ["GIGACHAD_BASE_DIR"]),
        login=os.environ["GIGACHAD_DEV_USER"],
        engine_folder=Path(os.environ["GIGACHAD_ENGINE_DIR"]),
    )


def create_repository(folder: Path) -> None:
    """Create a git repository with one commit in *folder*."""
    folder.mkdir(parents=True)
    for name, content in COMMITTED_FILES.items():
        (folder / name).write_text(content)
    git_text(folder, "init", "--quiet", "--initial-branch=main", env=GIT_WITHOUT_OWNER_SETTINGS)
    git_text(folder, "add", "--all", env=GIT_WITHOUT_OWNER_SETTINGS)
    git_text(folder, "commit", "--quiet", "--message=Add the converter", env=GIT_WITHOUT_OWNER_SETTINGS)


def mount_repository(scope: UserScope, folder: Path) -> Path:
    """Mount *folder* as the app's mount route does, returning its resolved path."""
    mounted = FileRoots(repository=PostgresFileRootRepository(scope), host_access=True).add_root(str(folder))
    repository_index.add(mounted)
    return mounted


def add_document(scope: UserScope, repository: Path) -> None:
    """Store the Markdown document in the project linked to *repository*."""
    documents = PostgresDataStore(scope)
    rename = PostgresProjectRenamer(scope, has_host_access=True).rename
    projects = ProjectStore(ChatStore(data_store=documents), rename=rename)
    project = DocumentScope(projects.ensure_folder_project(str(repository)))
    document_service.create(projects, documents, project, DOCUMENT_NAME, DOCUMENT.encode())


def build_session(repository: Path) -> SessionFile:
    """A finished conversation about *repository*, whose edit `add_thread` leaves uncommitted there."""
    session = SessionFile(working_directory=repository, started_at=datetime.now(UTC) - timedelta(minutes=5))
    session.add_entry("model_change", provider=MODEL["provider"], modelId=MODEL["model"])
    session.add_entry("thinking_level_change", thinkingLevel="low")
    session.add_entry("session_info", name=THREAD_TITLE)

    session.add_user_message("What does this repository do?")
    session.add_tool_call("read", {"path": "README.md"}, README)
    session.add_tool_call("read", {"path": "converter.py"}, CONVERTER)
    session.add_answer("It converts temperatures. So far `converter.py` knows only Celsius to Fahrenheit.")

    session.add_user_message("Add a conversion to Kelvin and run the tests.")
    last_line = CONVERTER.splitlines(keepends=True)[-1]
    edit = {"oldText": last_line, "newText": last_line + KELVIN_FUNCTION}
    changed_lines = (CONVERTER + KELVIN_FUNCTION).splitlines(keepends=True)
    patch = "".join(unified_diff(CONVERTER.splitlines(keepends=True), changed_lines, "converter.py", "converter.py"))
    session.add_tool_call(
        "edit", {"path": "converter.py", "edits": [edit]}, "Successfully replaced 1 block(s) in converter.py.", {"patch": patch},
    )
    session.add_tool_call("bash", {"command": "python3 -m unittest"}, "Ran 1 test in 0.000s\n\nOK\n")
    session.add_answer("I added `celsius_to_kelvin` to `converter.py`. The existing test still passes.")

    session.add_user_message("What is not committed yet?")
    session.add_tool_call("bash", {"command": "git status --short"}, " M converter.py\n")
    session.add_answer("Only the change of `converter.py`.")
    return session


def add_thread(pool: ConnectionPool, scope: UserScope, repository: Path, sessions_folder: Path) -> None:
    """Store a thread of the user that worked in *repository*, and the change it made there."""
    session = build_session(repository)
    session.write(sessions_folder)
    (repository / "converter.py").write_text(CONVERTER + KELVIN_FUNCTION)
    ThreadOwners(pool, scope.user_id).adopt(session.thread_id)


def main() -> None:
    target = read_target()
    upgrade(target.database_url)
    folder = target.data_folder / REPOSITORY_NAME
    create_repository(folder)
    with get_postgres_pool() as pool:
        scope = UserScope(pool, resolve_user(pool, target.login, device_id=None))
        repository = mount_repository(scope, folder)
        add_document(scope, repository)
        add_thread(pool, scope, repository, target.engine_folder / "sessions")


if __name__ == "__main__":
    main()
