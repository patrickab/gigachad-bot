"""Fills a claimed app before its processes start, so that a UI check finds one example of each kind of content.

- An `on_claim` step of `factory.yaml`: runs in the slot's checkout with the preview's environment, on an empty database
  without a schema. It runs at every claim, so it calls no model and no network
- Afterwards the login `GIGACHAD_DEV_USER` has a mounted git repository, a Markdown document in the project of that
  repository (a workbench file on disk: a stored document would move there when first opened and break its link), and
  three stored threads that work in the repository: a finished one, one ending in an error and a very long one.
  `preview_sample_plan.py` gives the repository a made-up factory plan
- The repository's commit holds the files of `preview_samples/` (LaTeX, PDF, image, notebook, long Markdown) and a
  `factory.yaml`, without which the factory board shows no columns. So its uncommitted change stays the one of the
  finished thread
- `links.json` in the data folder names a `?open=` link to each of these (contract app-links); the pool shows them to
  whoever claims the app, and `src/frontend/app/_components/deepLink.ts` reads the payloads
- Writes only into the preview's database, its data folder (which holds its memory stores) and its engine folder.
  HOME and the state folder are the owner's: the thread is owned through `ThreadOwners.adopt`, as `register` would
  append to the owner's record of threads, and git runs without the owner's settings
- The session file follows Pi's format as `packages/harness-bridge/src/pi/sessionFile.ts` reads it; the engine lists
  every session file it finds when it starts
- A failed run needs no repair: the next claim or refresh starts it on fresh data
"""

from base64 import urlsafe_b64encode
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from difflib import unified_diff
import json
import os
from pathlib import Path
import re
import shutil
import sys
from uuid import uuid4

from preview_sample_plan import add_sample_plan
from psycopg_pool import ConnectionPool

from config import WORKBENCH
from lib.content.chat_store import ChatStore
from lib.content.project_rename import PostgresProjectRenamer
from lib.content.project_store import ProjectStore
from lib.content.workbench import document_folder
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
COMMITTED_FILES = {
    "README.md": README,
    "converter.py": CONVERTER,
    "test_converter.py": CONVERTER_TEST,
    # Where the app builds a LaTeX file: opening one must not change the repository.
    ".gitignore": ".latex-build/\n",
    "factory.yaml": "gates:\n  - [python3, -m, unittest]\n",
}
SAMPLE_FILES = Path(__file__).with_name("preview_samples")
# The folder of the repository that holds the copy of `SAMPLE_FILES`.
SAMPLE_FOLDER = "docs"
# Name, kind of workspace item and file in `SAMPLE_FOLDER` of each link to a file.
FILE_LINKS = (
    ("Long Markdown document", "workbench", "temperature-handbook.md"),
    ("LaTeX document", "workbench", "temperature-scales.tex"),
    ("PDF", "document", "measurement-report.pdf"),
    ("Image", "document", "temperature-chart.png"),
    ("Notebook", "document", "conversion-analysis.ipynb"),
)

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

# Turns of the very long thread, every third one with a tool call.
LONG_THREAD_TURNS = 300
TURNS_PER_TOOL_CALL = 3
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
    memory_stores: Path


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

    def add_failed_answer(self, error_message: str) -> None:
        """Add the answer of a model call that failed, which ends its turn as failed."""
        self._add_message("assistant", [], **MODEL, usage=NO_USAGE, stopReason="error", errorMessage=error_message)

    def add_tool_call(
        self, tool: str, arguments: JsonObject, output: str, details: JsonObject | None = None, *, is_error: bool = False,
    ) -> None:
        """Add the assistant's call of *tool* and its result; *details* is what the tool records beside its output."""
        call_id = f"call_{len(self.entries)}"
        call = {"type": "toolCall", "id": call_id, "name": tool, "arguments": arguments}
        self._add_message("assistant", [call], **MODEL, usage=NO_USAGE, stopReason="toolUse")
        recorded = {} if details is None else {"details": details}
        self._add_message(
            "toolResult", [_text_block(output)], toolCallId=call_id, toolName=tool, isError=is_error, **recorded,
        )

    def write(self, sessions_folder: Path) -> None:
        """Write the session where Pi keeps the sessions of its working directory."""
        started_at = _iso_timestamp(self.started_at)
        header = {
            "type": "session", "version": 3, "id": self.thread_id, "timestamp": started_at, "cwd": str(self.working_directory),
        }
        workspace_folder = re.sub(r"[/\\:]", "-", str(self.working_directory).removeprefix("/"))
        file_name = f"{re.sub(r'[:.]', '-', started_at)}_{self.thread_id}.jsonl"
        path = sessions_folder / f"--{workspace_folder}--" / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{json.dumps(line)}\n" for line in [header, *self.entries]))

    def _next_time(self) -> datetime:
        return self.started_at + timedelta(seconds=len(self.entries) + 1)

    def _add_message(self, role: str, content: list[JsonObject], **fields: object) -> None:
        timestamp_ms = int(self._next_time().timestamp() * 1000)
        self.add_entry("message", message={"role": role, "content": content, **fields, "timestamp": timestamp_ms})


@dataclass(frozen=True, kw_only=True)
class SampleThreads:
    finished: SessionFile
    failed: SessionFile
    very_long: SessionFile


@dataclass(frozen=True, kw_only=True)
class ProjectDocument:
    path: Path
    project_slug: str


@dataclass(frozen=True, kw_only=True)
class AppLink:
    """One entry of `links.json`: what it shows, and what to append to the app's URL."""

    name: str
    path: str


def _text_block(text: str) -> JsonObject:
    return {"type": "text", "text": text}


def _iso_timestamp(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_target() -> PreviewTarget:
    """The preview named by the environment; exits with a message when a variable is missing."""
    names = ("GIGACHAD_DATABASE_URL", "GIGACHAD_BASE_DIR", "GIGACHAD_DEV_USER", "GIGACHAD_ENGINE_DIR", "MEMORY_STORE_ROOT")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        sys.exit(f"The preview seed needs {', '.join(missing)} in its environment")
    return PreviewTarget(
        database_url=os.environ["GIGACHAD_DATABASE_URL"],
        data_folder=Path(os.environ["GIGACHAD_BASE_DIR"]),
        login=os.environ["GIGACHAD_DEV_USER"],
        engine_folder=Path(os.environ["GIGACHAD_ENGINE_DIR"]),
        memory_stores=Path(os.environ["MEMORY_STORE_ROOT"]),
    )


def create_repository(folder: Path) -> None:
    """Create a git repository in *folder* whose last commit, which the sample plan's tasks name as theirs, adds the converter."""
    shutil.copytree(SAMPLE_FILES, folder / SAMPLE_FOLDER)
    git_text(folder, "init", "--quiet", "--initial-branch=main", env=GIT_WITHOUT_OWNER_SETTINGS)
    _commit_all(folder, "Add the sample documents")
    for name, content in COMMITTED_FILES.items():
        (folder / name).write_text(content)
    _commit_all(folder, "Add the converter")


def _commit_all(folder: Path, message: str) -> None:
    git_text(folder, "add", "--all", env=GIT_WITHOUT_OWNER_SETTINGS)
    git_text(folder, "commit", "--quiet", f"--message={message}", env=GIT_WITHOUT_OWNER_SETTINGS)


def mount_repository(scope: UserScope, folder: Path) -> Path:
    """Mount *folder* as the app's mount route does, returning its resolved path."""
    mounted = FileRoots(repository=PostgresFileRootRepository(scope), host_access=True).add_root(str(folder))
    repository_index.add(mounted)
    return mounted


def add_document(scope: UserScope, repository: Path) -> ProjectDocument:
    """Write the Markdown document into the workbench folder of the project linked to *repository*."""
    rename = PostgresProjectRenamer(scope, has_host_access=True).rename
    projects = ProjectStore(ChatStore(data_store=PostgresDataStore(scope)), rename=rename)
    slug = projects.ensure_folder_project(str(repository))
    path = document_folder(WORKBENCH, "markdown", slug, Path(DOCUMENT_NAME).stem) / DOCUMENT_NAME
    path.parent.mkdir(parents=True)
    path.write_text(DOCUMENT)
    projects.add_file(slug, str(path))
    return ProjectDocument(path=path, project_slug=slug)


def start_session(repository: Path, title: str, age: timedelta) -> SessionFile:
    """An empty conversation about *repository* that began *age* ago."""
    session = SessionFile(working_directory=repository, started_at=datetime.now(UTC) - age)
    session.add_entry("model_change", provider=MODEL["provider"], modelId=MODEL["model"])
    session.add_entry("thinking_level_change", thinkingLevel="low")
    session.add_entry("session_info", name=title)
    return session


def build_finished_session(repository: Path) -> SessionFile:
    """A finished conversation, whose edit `add_threads` leaves uncommitted in *repository*."""
    session = start_session(repository, "Add a Kelvin conversion", timedelta(minutes=5))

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


def build_failed_session(repository: Path) -> SessionFile:
    """A conversation whose last turn has a failed tool call and ends in a failed model call."""
    session = start_session(repository, "Publish the converter", timedelta(hours=1))
    session.add_user_message("Build a package of the converter.")
    session.add_tool_call("read", {"path": "README.md"}, README)
    missing_module = "/usr/bin/python3: No module named build\n\nCommand exited with code 1"
    session.add_tool_call("bash", {"command": "python3 -m build"}, missing_module, is_error=True)
    session.add_failed_answer('529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}')
    return session


def build_long_session(repository: Path) -> SessionFile:
    """A conversation of `LONG_THREAD_TURNS` turns, for checking how the app copes with a long history."""
    session = start_session(repository, "Convert a long series of readings", timedelta(days=1))
    for turn in range(1, LONG_THREAD_TURNS + 1):
        celsius = turn - 100
        fahrenheit = celsius * 9 / 5 + 32
        session.add_user_message(f"Reading {turn}: what is {celsius} °C in Fahrenheit?")
        if turn % TURNS_PER_TOOL_CALL == 0:
            code = f"from converter import celsius_to_fahrenheit as convert; print(convert({celsius}))"
            session.add_tool_call("bash", {"command": f"python3 -c '{code}'"}, f"{fahrenheit}\n")
        session.add_answer(f"{celsius} °C is **{fahrenheit:g} °F**: `{celsius} * 9 / 5 + 32`.")
    return session


def add_threads(pool: ConnectionPool, scope: UserScope, repository: Path, sessions_folder: Path) -> SampleThreads:
    """Store threads of the user that worked in *repository*, and the change the finished one made there."""
    threads = SampleThreads(
        finished=build_finished_session(repository),
        failed=build_failed_session(repository),
        very_long=build_long_session(repository),
    )
    owners = ThreadOwners(pool, scope.user_id)
    # The finished one last, so that its file is the newest.
    for session in (threads.very_long, threads.failed, threads.finished):
        session.write(sessions_folder)
        owners.adopt(session.thread_id)
    (repository / "converter.py").write_text(CONVERTER + KELVIN_FUNCTION)
    return threads


def open_link(name: str, **payload: str) -> AppLink:
    """The link that opens what *payload* names."""
    encoded = urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return AppLink(name=name, path=f"?open={encoded}")


def build_links(repository: Path, document: ProjectDocument, threads: SampleThreads) -> list[AppLink]:
    """A link to every sample, in the order shown: the document, agent chat, repository and factory board first."""
    slug = document.project_slug

    def thread_link(name: str, session: SessionFile) -> AppLink:
        return open_link(name, kind="thread", thread_id=session.thread_id, cwd=str(repository), project_slug=slug)

    first_links = [
        open_link("Markdown document", kind="workbench", path=str(document.path), project_slug=slug),
        thread_link("Finished agent chat", threads.finished),
        open_link("Uncommitted changes of the repository", kind="diff", path=str(repository)),
        open_link("Factory board of the repository", kind="factory", path=str(repository)),
    ]
    file_links = [
        open_link(name, kind=kind, path=str(repository / SAMPLE_FOLDER / file_name), project_slug=slug)
        for name, kind, file_name in FILE_LINKS
    ]
    other_thread_links = [
        thread_link("Agent chat ending in an error", threads.failed),
        thread_link("Very long agent chat", threads.very_long),
    ]
    return [*first_links, *file_links, *other_thread_links]


def main() -> None:
    target = read_target()
    upgrade(target.database_url)
    folder = target.data_folder / REPOSITORY_NAME
    create_repository(folder)
    with get_postgres_pool() as pool:
        scope = UserScope(pool, resolve_user(pool, target.login, device_id=None))
        repository = mount_repository(scope, folder)
        document = add_document(scope, repository)
        threads = add_threads(pool, scope, repository, target.engine_folder / "sessions")
    add_sample_plan(repository, target.data_folder, target.memory_stores)
    links = [asdict(link) for link in build_links(repository, document, threads)]
    (target.data_folder / "links.json").write_text(json.dumps(links))


if __name__ == "__main__":
    main()
