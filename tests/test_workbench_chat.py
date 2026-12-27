"""Workbench chats as role threads: the `/api/workbench/chat*` routes with engine and ownership faked, and the PDF text."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import ModuleType

import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes import workbench as workbench_route
from backend.routes.deps import (
    get_asset_store,
    get_document_store,
    get_file_roots,
    get_thread_configs,
    get_thread_imports,
    get_thread_owners,
)
import config
from lib.content import attachment_materialize, extract_queue, workbench_links
from lib.content.workbench_links import SessionLinks
from lib.foundation.git import run_git
from lib.host_files import latex_templates
from lib.model_access import pi_session_files
from lib.storage.storage_namespace import WORKBENCH_CHATS
from lib.threads import engine, user_threads, workbench_chats
from lib.threads.thread_configs import Deviations, ThreadConfig, ThreadIdentity
from lib.threads.thread_imports import ImportedThread
from lib.threads.thread_owners import ThreadNotOwned
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity, route_client
from tests.support.stores import MemoryAssetStore, MemoryDataStore, MirroringAssets, StoredAsset
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


class RevisionedDocs(MemoryDataStore):
    """Refuses a stale `expected` revision like `PostgresDataStore` (None writes unguarded), each write atomic.

    - With *meet*, reads of the links meet in pairs: two concurrent requests both read before either writes (a lone
      reader goes on after a short wait)
    - *interloper* (path, link) is stored once just before the first guarded write of the links, as by another worker
    """

    def __init__(self, *, meet: bool = False, interloper: tuple[str, dict] | None = None) -> None:
        super().__init__()
        self._meeting = threading.Barrier(2, timeout=0.5) if meet else None
        self._interloper = interloper
        self._writing = threading.Lock()

    def read_bytes(self, key):
        try:
            return super().read_bytes(key)
        finally:
            if key == WORKBENCH_CHATS and self._meeting is not None:
                with suppress(threading.BrokenBarrierError):
                    self._meeting.wait()

    def write_bytes(self, key, content, *, expected=None, meta=None):
        if key == WORKBENCH_CHATS and expected is not None and self._interloper is not None:
            path, link = self._interloper
            self._interloper = None
            stored = json.loads(super().read_bytes(key)[0])
            super().write_bytes(key, json.dumps({**stored, path: link}).encode())
        with self._writing:
            return super().write_bytes(key, content, expected=expected, meta=meta)


class FakeOwners:
    """`ThreadOwners` of one user: `owned` holds the user's thread ids, registration order."""

    def __init__(self) -> None:
        self.owned_ids: list[str] = []

    def register(self, thread_id: str) -> None:
        if thread_id not in self.owned_ids:
            self.owned_ids.append(thread_id)

    def require(self, thread_id: str) -> None:
        if thread_id not in self.owned_ids:
            raise ThreadNotOwned(thread_id)

    def owned(self) -> list[str]:
        return list(reversed(self.owned_ids))


class FakeEngine:
    """The `lib.threads.engine` thread calls of the routes: new threads get ids `t1`, `t2`, ...; `down` makes every call fail.

    `created` records each `create_thread` as (cwd, deviations, role); `other_calls` every other engine method asked.
    """

    def __init__(self) -> None:
        self.threads: dict[str, engine.ThreadSummary] = {}
        self.created: list[tuple[str, Deviations, str | None]] = []
        self.other_calls: list[str] = []
        self.down = False

    def _check_up(self) -> None:
        if self.down:
            raise engine.EngineUnavailable("engine down")

    async def create_thread(self, cwd, deviations, role=None, title=None, agent=None) -> engine.ThreadSummary:
        self._check_up()
        await asyncio.sleep(0)
        self.created.append((str(cwd), deviations, role))
        thread_id = f"t{len(self.created)}"
        self.threads[thread_id] = _summary(thread_id, str(cwd), role)
        return self.threads[thread_id]

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        self._check_up()
        if thread_id not in self.threads:
            raise engine.ThreadNotFound(thread_id)
        return self.threads[thread_id]

    async def move_thread(self, thread_id: str, folder: Path) -> engine.ThreadSummary:
        self._check_up()
        thread = self.threads[thread_id]
        if thread.status == "running":
            raise engine.EngineRejected(409, "A turn is running", "conflict")
        self.threads[thread_id] = thread.model_copy(update={"cwd": str(folder)})
        return self.threads[thread_id]

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        self._check_up()
        return [self.threads[thread_id] for thread_id in thread_ids if thread_id in self.threads]

    def add(self, thread_id: str, *, archived: bool = False) -> None:
        """A thread the engine has, made elsewhere."""
        self.threads[thread_id] = _summary(thread_id, "/elsewhere", None).model_copy(update={"archived": archived})


def _summary(thread_id: str, cwd: str, role: str | None) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id, title=None, cwd=cwd, harness="pi", model=engine.ModelRef(harness="pi", model="sonnet"),
        role=role, created_at="2026-11-19T10:00:00Z", updated_at="2026-11-19T10:00:00Z", status="idle",
        archived=False, pinned=False,
    )


@pytest.fixture(autouse=True)
def state_home(tmp_path, monkeypatch):
    """Keeps the lock files of opened chats out of the user's state folder."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "workbench"
    monkeypatch.setattr(config, "WORKBENCH", root)
    return root


@pytest.fixture
def vault(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    return vault


@pytest.fixture
def documents(tmp_path, monkeypatch):
    documents = tmp_path / "Documents"
    monkeypatch.setattr(config, "DOCUMENTS", documents)
    monkeypatch.setattr(attachment_materialize, "DOCUMENTS", documents)
    return documents


@pytest.fixture
def owners():
    return FakeOwners()


@pytest.fixture
def fake(monkeypatch):
    fake = FakeEngine()
    for name in ("create_thread", "get_thread", "list_threads", "move_thread"):
        monkeypatch.setattr(engine, name, getattr(fake, name))

    async def other_call(method: str, *args, timeout: float = 0) -> None:
        fake.other_calls.append(method)

    monkeypatch.setattr(engine, "_call", other_call)
    return fake


class FakeConfigs:
    """`ThreadConfigs` in memory: `records` holds each thread's record."""

    def __init__(self) -> None:
        self.records: dict[str, ThreadConfig] = {}

    def create(self, thread_id: str, config: ThreadConfig) -> bool:
        if thread_id in self.records:
            return False
        self.records[thread_id] = config
        return True

    def identities_of(self, thread_ids) -> dict[str, ThreadIdentity]:
        return {thread_id: self.records[thread_id] for thread_id in thread_ids if thread_id in self.records}


class FakeImports:
    """`ThreadImports` in memory, by original session id; `configs` is the thread config store the routes get beside it."""

    def __init__(self) -> None:
        self.records: dict[str, ImportedThread] = {}
        self.configs = FakeConfigs()

    def of_originals(self, session_ids) -> list[tuple[str, ImportedThread]]:
        return [(session_id, self.records[session_id]) for session_id in session_ids if session_id in self.records]


@pytest.fixture
def imports():
    return FakeImports()


@pytest.fixture
def docs():
    return MemoryDataStore()


@pytest.fixture
def assets():
    return MirroringAssets()


def _overrides(root, vault, docs, assets, owners, imports, *, has_host_access=True):
    return {
        get_request_identity: request_identity(has_host_access),
        get_file_roots: mounted_roots(vault, root),
        get_document_store: docs,
        get_asset_store: assets,
        get_thread_owners: owners,
        get_thread_imports: imports,
        get_thread_configs: imports.configs,
    }


@pytest.fixture
def client(root, vault, docs, assets, documents, owners, imports):
    return route_client(workbench_route.router, overrides=_overrides(root, vault, docs, assets, owners, imports))


def _markdown(root):
    file = root / "markdown" / "thesis" / "notes" / "notes.md"
    file.parent.mkdir(parents=True)
    file.write_text("# Notes\n", encoding="utf-8")
    return file


def _stored(docs, key):
    return json.loads(docs.read_bytes(key)[0])


def _seeded(docs, links):
    docs.write_bytes(WORKBENCH_CHATS, json.dumps(links).encode())


# Routes


def test_a_markdown_chat_starts_a_role_thread_in_its_kind_directory_registered_before_it_is_linked(
    client, fake, owners, root, docs, imports
):
    file = _markdown(root)
    linked_at_register = []
    register = owners.register
    owners.register = lambda thread_id: (linked_at_register.append(docs.is_file(WORKBENCH_CHATS)), register(thread_id))

    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert opened["thread"]["threadId"] == "t1" and opened["thread"]["role"] == "workbench-markdown"
    assert opened["link"] == {"session_id": "t1", "session_ids": ["t1"], "moved": []}
    assert (opened["kind"], opened["cwd"], opened["pdf_text"], opened["templates"]) == ("markdown", str(root / "markdown"), None, None)
    assert fake.created == [(str(root / "markdown"), Deviations(), "workbench-markdown")]
    assert owners.owned_ids == ["t1"] and linked_at_register == [False]
    assert imports.configs.records == {"t1": ThreadConfig(role="workbench-markdown", deviations=Deviations())}
    assert _stored(docs, WORKBENCH_CHATS) == {str(file): {"active": "t1", "sessions": ["t1"]}}


def test_a_new_chat_starts_its_thread_through_the_shared_module(client, root, docs, monkeypatch):
    file = _markdown(root)

    async def start(owners, configs, folder: Path, config: ThreadConfig, title: str | None = None) -> engine.ThreadSummary:
        return _summary("shared", str(folder), config.role)

    monkeypatch.setattr(user_threads, "start", start)

    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert (opened["thread"]["threadId"], opened["thread"]["role"]) == ("shared", "workbench-markdown")
    assert _stored(docs, WORKBENCH_CHATS) == {str(file): {"active": "shared", "sessions": ["shared"]}}


def test_reopening_resumes_the_active_owned_thread(client, fake, root):
    file = _markdown(root)
    client.post("/api/workbench/chat", json={"path": str(file)})

    reopened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert reopened["thread"]["threadId"] == "t1"
    assert len(fake.created) == 1


def test_new_and_switch_keep_every_thread_listed(client, fake, root):
    file = _markdown(root)
    client.post("/api/workbench/chat", json={"path": str(file)})

    assert client.post("/api/workbench/chat", json={"path": str(file), "new": True}).json()["link"] == {
        "session_id": "t2", "session_ids": ["t1", "t2"], "moved": [],
    }
    switched = client.post("/api/workbench/chat", json={"path": str(file), "thread_id": "t1"}).json()
    assert switched["link"] == {"session_id": "t1", "session_ids": ["t1", "t2"], "moved": []}

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()
    assert listed["link"]["session_id"] == "t1"
    assert [thread["threadId"] for thread in listed["threads"]] == ["t1", "t2"]


@pytest.mark.parametrize("active", ["lost", "foreign"])
def test_an_active_thread_lost_or_not_owned_is_replaced_but_a_named_one_answers_404(client, fake, owners, root, docs, active):
    file = _markdown(root)
    if active == "lost":
        owners.register(active)
    else:
        fake.add(active)
    _seeded(docs, {str(file): {"active": active, "sessions": [active]}})

    named = client.post("/api/workbench/chat", json={"path": str(file), "thread_id": active})
    assert named.status_code == 404
    assert _stored(docs, WORKBENCH_CHATS) == {str(file): {"active": active, "sessions": [active]}}
    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert opened["thread"]["threadId"] == "t1"
    assert opened["link"] == {"session_id": "t1", "session_ids": ["t1"], "moved": []}


@pytest.mark.parametrize(
    ("active", "body"),
    [("t1", {}), ("t1", {"new": True}), ("t1", {"thread_id": "t1"}), ("foreign", {})],
    ids=["active", "new", "named", "active-thread-not-owned"],
)
def test_engine_down_answers_503_without_touching_the_link(client, fake, owners, root, docs, active, body):
    file = _markdown(root)
    link = {str(file): {"active": active, "sessions": [active]}}
    _seeded(docs, link)
    owners.register("t1")
    fake.down = True

    answered = client.post("/api/workbench/chat", json={"path": str(file), **body})

    assert answered.status_code == 503
    assert _stored(docs, WORKBENCH_CHATS) == link


def test_the_model_chooses_a_new_threads_model_but_a_resumed_one_keeps_its_own(client, fake, root, imports):
    file = _markdown(root)
    model = {"harness": "claudeCode", "model": "claude-haiku-4-5", "thinking": "low"}

    client.post("/api/workbench/chat", json={"path": str(file), "model": model})
    client.post("/api/workbench/chat", json={"path": str(file), "model": model})
    client.post("/api/workbench/chat", json={"path": str(file), "new": True, "model": model})

    chosen = Deviations(harness="claudeCode", model="claude-haiku-4-5", thinking="low")
    assert [created[1] for created in fake.created] == [chosen, chosen]
    assert [config.deviations for config in imports.configs.records.values()] == [chosen, chosen]


def test_chats_lists_only_owned_unarchived_threads_the_engine_still_has(client, fake, owners, root, docs):
    file = _markdown(root)
    for thread_id in ("mine", "archived", "lost"):
        owners.register(thread_id)
    fake.add("mine")
    fake.add("archived", archived=True)
    fake.add("foreign")
    _seeded(docs, {str(file): {"active": "mine", "sessions": ["foreign", "lost", "archived", "mine"]}})

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()

    assert [thread["threadId"] for thread in listed["threads"]] == ["mine"]
    assert listed["link"]["session_ids"] == ["foreign", "lost", "archived", "mine"]


def test_a_latex_file_chats_in_its_project_folder_even_at_a_repository_top_and_answers_the_template_sets(client, fake, vault):
    repository = vault / "paper"
    repository.mkdir()
    run_git(repository, "init", "-q")
    tex = repository / "main.tex"
    tex.write_text("\\documentclass{article}\n\\begin{document}\n\\end{document}\n", encoding="utf-8")

    for path in (tex, repository):
        opened = client.post("/api/workbench/chat", json={"path": str(path), "new": True}).json()
        assert (opened["kind"], opened["cwd"]) == ("latex", str(repository))
        assert opened["templates"] == str(latex_templates.TEMPLATE_SETS)
    assert fake.created == [(str(repository), Deviations(), "workbench-latex")] * 2
    assert not (repository / ".omp").exists()


def _latex_document(folder):
    folder.mkdir(parents=True)
    tex = folder / "main.tex"
    tex.write_text("\\documentclass{article}\n\\begin{document}\n\\end{document}\n", encoding="utf-8")
    return tex


@pytest.mark.parametrize(("status", "is_moved"), [("idle", True), ("running", False)])
def test_after_a_project_rename_the_same_thread_continues_in_the_new_folder_once_idle(client, fake, root, docs, status, is_moved):
    old_folder = root / "latex" / "old" / "talk"
    new_folder = root / "latex" / "new" / "talk"
    tex = _latex_document(old_folder)
    client.post("/api/workbench/chat", json={"path": str(tex)})
    fake.threads["t1"] = fake.threads["t1"].model_copy(update={"status": status})
    old_folder.parent.rename(new_folder.parent)
    _seeded(docs, {str(new_folder / "main.tex"): {"active": "t1", "sessions": ["t1"]}})

    opened = client.post("/api/workbench/chat", json={"path": str(new_folder / "main.tex")})

    assert opened.status_code == 200
    thread = opened.json()["thread"]
    assert (thread["threadId"], thread["cwd"]) == ("t1", str(new_folder if is_moved else old_folder))
    assert len(fake.created) == 1


def test_a_resumed_thread_whose_folder_still_exists_stays_there(client, fake, owners, root, vault, docs):
    tex = _latex_document(root / "latex" / "thesis" / "talk")
    owners.register("t1")
    fake.threads["t1"] = _summary("t1", str(vault), "workbench-latex")
    _seeded(docs, {str(tex): {"active": "t1", "sessions": ["t1"]}})

    opened = client.post("/api/workbench/chat", json={"path": str(tex)}).json()

    assert (opened["thread"]["threadId"], opened["thread"]["cwd"]) == ("t1", str(vault))


def test_an_attached_chat_joins_the_history_and_is_owed_the_path(client, fake, owners, root, vault):
    tex = _latex_document(root / "latex" / "thesis" / "talk")
    first = client.post("/api/workbench/chat", json={"path": str(tex)}).json()["thread"]["threadId"]
    owners.register("chat")
    fake.threads["chat"] = _summary("chat", str(vault), "coding")

    attached = client.post("/api/workbench/chat", json={"path": str(tex), "thread_id": "chat"}).json()

    assert attached["link"] == {"session_id": "chat", "session_ids": [first, "chat"], "moved": ["chat"]}
    assert attached["thread"]["cwd"] == str(vault)
    client.post("/api/workbench/chat/informed", json={"path": str(tex), "thread_id": "chat"})
    again = client.post("/api/workbench/chat", json={"path": str(tex), "thread_id": "chat"}).json()
    assert again["link"]["moved"] == []


def test_a_canvas_and_a_notebook_chat_where_they_did(client, fake, root, vault, docs):
    key = "project/thesis/document/board.canvas"
    docs.write_bytes(key, b"{}")
    notebook = vault / "lab" / "run.ipynb"
    notebook.parent.mkdir()
    notebook.write_text("{}", encoding="utf-8")

    canvas = client.post("/api/workbench/chat", json={"path": key}).json()
    lab = client.post("/api/workbench/chat", json={"path": str(notebook)}).json()

    assert (canvas["kind"], canvas["cwd"]) == ("canvas", str(root / "canvas"))
    assert (root / "canvas").is_dir()
    assert (lab["kind"], lab["cwd"]) == ("notebook", str(vault))
    assert [created[2] for created in fake.created] == ["workbench-canvas", "workbench-notebook"]


@pytest.mark.parametrize(("path", "status", "detail"), [
    ("relative.md", 400, "Path must be absolute or a canvas key"),
    ("/outside/file.md", 403, "Unknown file path"),
    ("/usr", 403, "Unknown folder"),
    ("project/thesis/document/gone.canvas", 404, "Canvas not found"),
])
def test_invalid_targets_are_refused_before_the_engine(client, fake, path, status, detail):
    refused = client.post("/api/workbench/chat", json={"path": path})
    assert (refused.status_code, refused.json()["detail"]) == (status, detail)
    assert fake.created == []


def test_a_missing_file_inside_the_roots_answers_404(client, fake, vault):
    assert client.post("/api/workbench/chat", json={"path": str(vault / "gone.md")}).status_code == 404
    assert fake.created == []


def test_listing_and_informing_refuse_a_relative_path(client):
    assert client.get("/api/workbench/chats", params={"path": "relative.md"}).status_code == 400
    assert client.post("/api/workbench/chat/informed", json={"path": "relative.md", "thread_id": "t1"}).status_code == 400


def test_a_folder_without_latex_and_a_file_of_another_kind_are_refused(client, fake, vault):
    (vault / "data.csv").write_text("a,b\n", encoding="utf-8")
    assert client.post("/api/workbench/chat", json={"path": str(vault)}).status_code == 400
    assert client.post("/api/workbench/chat", json={"path": str(vault / "data.csv")}).status_code == 400
    assert fake.created == []


def test_a_pdf_chat_names_its_extracted_text_or_says_it_is_pending_or_failed(client, fake, vault, assets, documents, monkeypatch):
    queued = []
    monkeypatch.setattr(extract_queue, "enqueue", lambda pdf: queued.append(pdf.name))
    pdf = vault / "paper.pdf"
    pdf.write_bytes(b"%PDF-1")

    pending = client.post("/api/workbench/chat", json={"path": str(pdf)}).json()
    assert pending["pdf_text"] == {"state": "pending", "path": None}
    assert queued == ["paper.pdf"]

    failed_pdf = ("paper.pdf", hashlib.sha256(b"%PDF-1").hexdigest())
    failures = {failed_pdf: extract_queue.ExtractionFailure()}
    monkeypatch.setattr(extract_queue, "current_failure", lambda name, sha256: failures.get((name, sha256)))
    failed = client.post("/api/workbench/chat", json={"path": str(pdf)}).json()
    assert failed["pdf_text"] == {"state": "failed", "path": None}

    assets.assets["Mineru/paper.md"] = StoredAsset("Mineru/paper.md", b"# Paper\n", "mineru_markdown", "text/markdown")
    ready = client.post("/api/workbench/chat", json={"path": str(pdf)}).json()

    text = documents / "Mineru" / "paper.md"
    assert ready["pdf_text"] == {"state": "ready", "path": str(text)}
    assert text.read_text(encoding="utf-8") == "# Paper\n"
    assert ready["kind"] == "pdf" and ready["thread"]["role"] == "workbench-pdf"


class ReplacedWhileRead(MirroringAssets):
    """Replaces the PDF `paper.pdf` on another thread right after the *at_read*-th read of its cached text.

    The read returns once the replacement is done, or after a short wait when the replacement has to wait for a lock.
    """

    def __init__(self, at_read: int) -> None:
        super().__init__()
        self.assets["PDFs/paper.pdf"] = StoredAsset("PDFs/paper.pdf", b"%PDF-1", "pdf", "application/pdf")
        self.assets["Mineru/paper.md"] = StoredAsset("Mineru/paper.md", b"# Old\n", "mineru_markdown", "text/markdown")
        self._reads_left = at_read
        self.replacement = threading.Thread(
            target=attachment_materialize.replace_library_pdf, args=(self, "paper.pdf", b"%PDF-2")
        )

    def read(self, key):
        asset = super().read(key)
        if key == "Mineru/paper.md":
            self._reads_left -= 1
            if self._reads_left == 0:
                self.replacement.start()
                self.replacement.join(timeout=0.5)
        return asset


@pytest.mark.parametrize("at_read", [1, 2], ids=["after-the-sync", "before-the-copy"])
def test_a_pdf_replaced_while_its_chat_opens_leaves_no_old_text(
    root, vault, docs, documents, owners, imports, fake, at_read, monkeypatch
):
    monkeypatch.setattr(extract_queue, "enqueue", lambda pdf: None)
    assets = ReplacedWhileRead(at_read)
    client = route_client(workbench_route.router, overrides=_overrides(root, vault, docs, assets, owners, imports))
    pdf = vault / "paper.pdf"
    pdf.write_bytes(b"%PDF-1")

    opened = client.post("/api/workbench/chat", json={"path": str(pdf)})
    assets.replacement.join()

    assert opened.status_code == 200
    assert not (documents / "Mineru" / "paper.md").exists()


def test_a_thread_told_the_new_path_stops_owing_it(client, root, docs):
    file = _markdown(root)
    _seeded(docs, {str(file): {"active": "t1", "sessions": ["t1"], "moved": ["t1"]}})

    told = client.post("/api/workbench/chat/informed", json={"path": str(file), "thread_id": "t1"}).json()

    assert told == {"session_id": "t1", "session_ids": ["t1"], "moved": []}


# Pi sessions linked before chats were threads


def test_a_file_chat_lists_owned_and_imported_threads_without_searching_session_folders(
    client, fake, owners, imports, root, docs, monkeypatch
):
    file = _markdown(root)
    searched = []
    monkeypatch.setattr(pi_session_files, "find_session_file", lambda session_id, roots: searched.append(session_id))
    imports.records["pi-old"] = ImportedThread("imported-old", "pi", Path("/sessions/2026_pi-old.jsonl"), True, None)
    for thread_id in ("mine", "imported-old"):
        owners.register(thread_id)
        fake.add(thread_id)
    _seeded(docs, {str(file): {"active": "mine", "sessions": ["mine", "pi-old", "pi-unknown"]}})

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()

    assert [thread["threadId"] for thread in listed["threads"]] == ["mine", "imported-old"]
    assert listed["link"]["session_ids"] == ["mine", "imported-old", "pi-unknown"]
    assert searched == []


def test_a_linked_pi_session_with_a_recorded_import_opens_as_its_imported_thread(client, fake, owners, imports, root, docs):
    file = _markdown(root)
    imports.records["pi-old"] = ImportedThread("imported-old", "pi", Path("/sessions/2026_pi-old.jsonl"), True, None)
    owners.register("imported-old")
    fake.add("imported-old")
    _seeded(docs, {str(file): {"active": "pi-old", "sessions": ["pi-old"], "moved": ["pi-old"]}})

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()
    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert [thread["threadId"] for thread in listed["threads"]] == ["imported-old"]
    assert listed["link"] == {"session_id": "imported-old", "session_ids": ["imported-old"], "moved": ["imported-old"]}
    assert opened["thread"]["threadId"] == "imported-old" and fake.created == []
    assert _stored(docs, WORKBENCH_CHATS) == {
        str(file): {"active": "imported-old", "sessions": ["imported-old"], "moved": ["imported-old"]},
    }
    assert fake.other_calls == []


def test_a_linked_pi_session_without_a_recorded_import_is_not_listed_and_replaced_when_active(
    client, fake, owners, root, docs
):
    file = _markdown(root)
    _seeded(docs, {str(file): {"active": "pi-unrecorded", "sessions": ["pi-unrecorded"]}})

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()
    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert listed["threads"] == [] and listed["link"]["session_ids"] == ["pi-unrecorded"]
    assert opened["link"] == {"session_id": "t1", "session_ids": ["t1"], "moved": []}
    assert owners.owned_ids == ["t1"]
    assert fake.other_calls == []


def test_logins_without_host_access_cannot_open_chats(root, vault, docs, owners, imports, fake):
    overrides = _overrides(root, vault, docs, MemoryAssetStore(), owners, imports, has_host_access=False)
    client = route_client(workbench_route.router, overrides=overrides)
    assert client.post("/api/workbench/chat", json={"path": str(_markdown(root))}).status_code == 403
    assert fake.created == []


# Concurrent opens


def _async_client(root, vault, docs, owners):
    overrides = _overrides(root, vault, docs, MirroringAssets(), owners, FakeImports())
    app = route_client(workbench_route.router, overrides=overrides).app
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize("seeded", [False, True], ids=["first-links", "stored-links"])
async def test_concurrent_first_opens_of_two_files_keep_both_links(root, vault, documents, owners, fake, seeded):
    docs = RevisionedDocs(meet=True)
    other = {"/elsewhere.md": {"active": "t0", "sessions": ["t0"]}} if seeded else {}
    if seeded:
        _seeded(docs, other)
    first, second = _markdown(root), root / "markdown" / "thesis" / "notes" / "draft.md"
    second.write_text("# Draft\n", encoding="utf-8")

    async with _async_client(root, vault, docs, owners) as client:
        opened = await asyncio.gather(*(client.post("/api/workbench/chat", json={"path": str(path)}) for path in (first, second)))

    assert [response.status_code for response in opened] == [200, 200]
    paths = (str(first), str(second))
    threads = {path: response.json()["thread"]["threadId"] for path, response in zip(paths, opened, strict=True)}
    assert _stored(docs, WORKBENCH_CHATS) == {
        **other, **{path: {"active": thread, "sessions": [thread]} for path, thread in threads.items()},
    }


@pytest.mark.parametrize("seeded", [False, True], ids=["first-links", "stored-links"])
async def test_concurrent_first_opens_of_one_file_share_one_thread(root, vault, documents, owners, fake, seeded):
    docs = RevisionedDocs(meet=True)
    other = {"/elsewhere.md": {"active": "t0", "sessions": ["t0"]}} if seeded else {}
    if seeded:
        _seeded(docs, other)
    file = _markdown(root)

    async with _async_client(root, vault, docs, owners) as client:
        opened = await asyncio.gather(*(client.post("/api/workbench/chat", json={"path": str(file)}) for _ in range(2)))

    assert [response.status_code for response in opened] == [200, 200]
    assert [response.json()["thread"]["threadId"] for response in opened] == ["t1", "t1"]
    assert list(fake.threads) == ["t1"]
    assert _stored(docs, WORKBENCH_CHATS) == {**other, str(file): {"active": "t1", "sessions": ["t1"]}}


def _imported_by_another_worker(module: ModuleType, monkeypatch) -> ModuleType:
    """A second import of *module*: it shares no in-memory lock with the first, as in another worker process."""
    spec = importlib.util.spec_from_file_location(f"{module.__name__}_of_another_worker", module.__file__)
    imported = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, imported)
    spec.loader.exec_module(imported)
    return imported


async def test_opens_of_one_file_in_two_workers_start_one_thread(root, vault, documents, owners, fake, monkeypatch):
    docs = RevisionedDocs(meet=True)
    imports = FakeImports()
    file = _markdown(root)
    workers = (workbench_chats, _imported_by_another_worker(workbench_chats, monkeypatch))
    chats = [
        worker.DocumentChats(docs, mounted_roots(vault, root), MirroringAssets(), owners, imports, imports.configs)
        for worker in workers
    ]

    opened = await asyncio.gather(*(each.open(str(file), thread_id=None, new=False, model=None) for each in chats))

    assert [chat.thread.thread_id for chat in opened] == ["t1", "t1"]
    assert list(fake.threads) == ["t1"]


def test_first_links_two_workers_store_at_once_are_both_kept(monkeypatch):
    docs = RevisionedDocs(meet=True)
    workers = (workbench_links, _imported_by_another_worker(workbench_links, monkeypatch))

    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda worker, path: worker.SessionLinks(docs).activate(path, "t1"), workers, ("/a.md", "/b.md")))

    assert set(_stored(docs, WORKBENCH_CHATS)) == {"/a.md", "/b.md"}


def test_a_link_another_worker_stored_meanwhile_is_kept():
    docs = RevisionedDocs(interloper=("/c.md", {"active": "t3", "sessions": ["t3"]}))
    _seeded(docs, {"/b.md": {"active": "t2", "sessions": ["t2"]}})

    SessionLinks(docs).activate("/a.md", "t1")

    assert _stored(docs, WORKBENCH_CHATS) == {
        "/b.md": {"active": "t2", "sessions": ["t2"]},
        "/c.md": {"active": "t3", "sessions": ["t3"]},
        "/a.md": {"active": "t1", "sessions": ["t1"]},
    }
