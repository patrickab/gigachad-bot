"""Workbench chats as role threads: the `/api/workbench/chat*` routes over a faked `lib.engine` and ownership, and the PDF text."""

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import threading

import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes import workbench as workbench_route
from backend.routes.deps import get_asset_store, get_document_store, get_file_roots, get_thread_imports, get_thread_owners
from backend.routes.threads import get_thread_configs
import config
from lib import engine, extract_queue, latex_templates, pi_session_files
from lib.git import run_git
from lib.storage_namespace import WORKBENCH_CHATS
from lib.thread_configs import Deviations, ThreadConfig
from lib.thread_imports import DuplicateImport, ImportedThread
from lib.thread_owners import ThreadNotOwned
from lib.workbench.links import SessionLinks
from tests.conftest import mounted_roots, request_identity, route_client
from tests.fakes import MemoryAssetStore, MemoryDataStore, MirroringAssets, StoredAsset


class RevisionedDocs(MemoryDataStore):
    """Refuses a stale `expected` revision like `PostgresDataStore` (None writes unguarded).

    - With *meet*, reads of the links meet in pairs: two concurrent requests both read before either writes (a lone
      reader goes on after a short wait)
    - *interloper* (path, link) is stored once just before the first guarded write of the links, as by another worker
    """

    def __init__(self, *, meet: bool = False, interloper: tuple[str, dict] | None = None) -> None:
        super().__init__()
        self._meeting = threading.Barrier(2, timeout=0.5) if meet else None
        self._interloper = interloper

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
        return super().write_bytes(key, content, expected=expected, meta=meta)


class FakeOwners:
    """`ThreadOwners` of one user: `owned` holds the user's thread ids, registration order."""

    def __init__(self) -> None:
        self.owned_ids: list[str] = []

    def register(self, thread_id: str) -> None:
        if thread_id not in self.owned_ids:
            self.owned_ids.append(thread_id)

    register_import = register

    def require(self, thread_id: str) -> None:
        if thread_id not in self.owned_ids:
            raise ThreadNotOwned(thread_id)

    def owned(self) -> list[str]:
        return list(reversed(self.owned_ids))


class FakeEngine:
    """The `lib.engine` thread calls of the routes: new threads get ids `t1`, `t2`, ...; `down` makes every call fail.

    `created` records each `create_thread` as (cwd, deviations, role).
    """

    def __init__(self) -> None:
        self.threads: dict[str, engine.ThreadSummary] = {}
        self.created: list[tuple[str, Deviations, str | None]] = []
        # Session file -> the thread imported from it; files in `refused` the engine will not import.
        self.imported: dict[Path, str] = {}
        self.refused: set[Path] = set()
        self.down = False

    def _check_up(self) -> None:
        if self.down:
            raise engine.EngineUnavailable("engine down")

    async def create_thread(self, cwd, deviations, role=None, title=None) -> engine.ThreadSummary:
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

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        self._check_up()
        return [self.threads[thread_id] for thread_id in thread_ids if thread_id in self.threads]

    async def import_session(self, file: Path) -> engine.ThreadSummary:
        self._check_up()
        if file in self.refused:
            raise engine.EngineRejected(400, "workspace is gone", "invalid_input")
        thread_id = self.imported.setdefault(file, f"imported-{file.stem}")
        self.threads[thread_id] = _summary(thread_id, "/elsewhere", None)
        return self.threads[thread_id]

    async def items(self, thread_id: str) -> list[engine.Item]:
        return [{"id": f"{thread_id}-history-1"}, {"id": f"{thread_id}-history-2"}]

    def add(self, thread_id: str, *, archived: bool = False) -> None:
        """A thread the engine has, made elsewhere."""
        self.threads[thread_id] = _summary(thread_id, "/elsewhere", None).model_copy(update={"archived": archived})


def _summary(thread_id: str, cwd: str, role: str | None) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id, title=None, cwd=cwd, harness="pi", model=engine.ModelRef(harness="pi", model="sonnet"),
        role=role, created_at="2026-11-19T10:00:00Z", updated_at="2026-11-19T10:00:00Z", status="idle",
        archived=False, pinned=False,
    )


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
    return documents


@pytest.fixture
def owners():
    return FakeOwners()


@pytest.fixture
def fake(monkeypatch):
    fake = FakeEngine()
    for name in ("create_thread", "get_thread", "list_threads", "import_session", "items"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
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


class FakeImports:
    """`ThreadImports` in memory, by session file; `configs` takes the records of imported threads."""

    def __init__(self) -> None:
        self.records: dict[Path, ImportedThread] = {}
        self.configs = FakeConfigs()

    def by_path(self, path: Path) -> ImportedThread | None:
        return self.records.get(path)

    def record(self, imported: ImportedThread) -> None:
        if imported.path in self.records:
            raise DuplicateImport(str(imported.path))
        self.records[imported.path] = imported


@pytest.fixture
def imports():
    return FakeImports()


@pytest.fixture
def pi_sessions(monkeypatch):
    """The Pi session file lookup: Pi session id -> (session file, archived)."""
    sessions: dict[str, tuple[Path, bool]] = {}

    def find_session_file(session_id, roots):
        return sessions[session_id][0] if session_id in sessions else None

    monkeypatch.setattr(pi_session_files, "find_session_file", find_session_file)
    return sessions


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
def client(root, vault, docs, assets, documents, owners, imports, pi_sessions):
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


@pytest.mark.parametrize("body", [{}, {"new": True}, {"thread_id": "t1"}], ids=["active", "new", "named"])
def test_engine_down_answers_503_without_touching_the_link(client, fake, owners, root, docs, body):
    file = _markdown(root)
    _seeded(docs, {str(file): {"active": "t1", "sessions": ["t1"]}})
    owners.register("t1")
    fake.down = True

    answered = client.post("/api/workbench/chat", json={"path": str(file), **body})

    assert answered.status_code == 503
    assert _stored(docs, WORKBENCH_CHATS) == {str(file): {"active": "t1", "sessions": ["t1"]}}


def test_engine_down_while_replacing_a_foreign_active_thread_keeps_the_link(client, fake, root, docs):
    file = _markdown(root)
    _seeded(docs, {str(file): {"active": "foreign", "sessions": ["foreign"]}})
    fake.down = True

    assert client.post("/api/workbench/chat", json={"path": str(file)}).status_code == 503
    assert _stored(docs, WORKBENCH_CHATS) == {str(file): {"active": "foreign", "sessions": ["foreign"]}}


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


@pytest.mark.parametrize(("path", "status"), [
    ("relative.md", 400), ("/outside/file.md", 403), ("project/thesis/document/gone.canvas", 404),
])
def test_invalid_targets_are_refused_before_the_engine(client, fake, path, status):
    assert client.post("/api/workbench/chat", json={"path": path}).status_code == status
    assert fake.created == []


def test_a_folder_without_latex_and_a_file_of_another_kind_are_refused(client, fake, vault):
    (vault / "data.csv").write_text("a,b\n", encoding="utf-8")
    assert client.post("/api/workbench/chat", json={"path": str(vault)}).status_code == 400
    assert client.post("/api/workbench/chat", json={"path": str(vault / "data.csv")}).status_code == 400
    assert fake.created == []


def test_a_pdf_chat_names_its_extracted_text_or_says_it_is_pending(client, fake, vault, assets, documents, monkeypatch):
    queued = []
    monkeypatch.setattr(extract_queue, "enqueue", lambda name, content, store: queued.append(name))
    pdf = vault / "paper.pdf"
    pdf.write_bytes(b"%PDF-1")

    pending = client.post("/api/workbench/chat", json={"path": str(pdf)}).json()
    assert pending["pdf_text"] == {"state": "pending", "path": None}
    assert queued == ["paper.pdf"]

    assets.assets["Mineru/paper.md"] = StoredAsset("Mineru/paper.md", b"# Paper\n", "mineru_markdown", "text/markdown")
    ready = client.post("/api/workbench/chat", json={"path": str(pdf)}).json()

    text = documents / "Mineru" / "paper.md"
    assert ready["pdf_text"] == {"state": "ready", "path": str(text)}
    assert text.read_text(encoding="utf-8") == "# Paper\n"
    assert ready["kind"] == "pdf" and ready["thread"]["role"] == "workbench-pdf"


def test_a_thread_told_the_new_path_stops_owing_it(client, root, docs):
    file = _markdown(root)
    _seeded(docs, {str(file): {"active": "t1", "sessions": ["t1"], "moved": ["t1"]}})

    told = client.post("/api/workbench/chat/informed", json={"path": str(file), "thread_id": "t1"}).json()

    assert told == {"session_id": "t1", "session_ids": ["t1"], "moved": []}


# Pi sessions linked before chats were threads


def test_a_linked_pi_session_becomes_its_imported_thread(client, fake, owners, imports, pi_sessions, root, docs, tmp_path):
    file = _markdown(root)
    session_file = tmp_path / "sessions" / "old.jsonl"
    pi_sessions["pi-old"] = (session_file, False)
    imports.record(ImportedThread("imported-old", "pi", session_file, True, None))
    owners.register("imported-old")
    fake.add("imported-old")
    _seeded(docs, {str(file): {"active": "pi-old", "sessions": ["pi-old"], "moved": ["pi-old"]}})

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()

    assert [thread["threadId"] for thread in listed["threads"]] == ["imported-old"]
    assert listed["link"] == {"session_id": "imported-old", "session_ids": ["imported-old"], "moved": ["imported-old"]}
    assert _stored(docs, WORKBENCH_CHATS) == {
        str(file): {"active": "imported-old", "sessions": ["imported-old"], "moved": ["imported-old"]},
    }
    assert fake.imported == {}


def test_a_linked_pi_session_not_imported_yet_is_imported_on_demand_and_resumed(
    client, fake, owners, imports, pi_sessions, root, docs, tmp_path
):
    file = _markdown(root)
    current, archived = tmp_path / "sessions" / "current.jsonl", tmp_path / "sessions-archive" / "archived.jsonl"
    pi_sessions.update({"pi-current": (current, False), "pi-archived": (archived, True)})
    _seeded(docs, {str(file): {"active": "pi-current", "sessions": ["pi-archived", "pi-current"]}})

    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert opened["thread"]["threadId"] == "imported-current" and fake.created == []
    assert opened["link"]["session_ids"] == ["imported-archived", "imported-current"]
    assert owners.owned_ids == ["imported-archived", "imported-current"]
    assert imports.records[current] == ImportedThread("imported-current", "pi", current, True, "imported-current-history-2")
    assert imports.records[archived].thread_id == "imported-archived"


def test_a_pi_session_the_engine_refuses_to_import_is_not_listed_and_replaced_when_active(
    client, fake, owners, imports, pi_sessions, root, docs, tmp_path
):
    file = _markdown(root)
    refused = tmp_path / "sessions" / "refused.jsonl"
    pi_sessions["pi-refused"] = (refused, False)
    fake.refused.add(refused)
    _seeded(docs, {str(file): {"active": "pi-refused", "sessions": ["pi-refused"]}})

    listed = client.get("/api/workbench/chats", params={"path": str(file)}).json()
    opened = client.post("/api/workbench/chat", json={"path": str(file)}).json()

    assert listed["threads"] == [] and listed["link"]["session_ids"] == ["pi-refused"]
    assert opened["link"] == {"session_id": "t1", "session_ids": ["t1"], "moved": []}
    assert imports.records == {}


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


def test_a_link_another_worker_stored_meanwhile_is_kept():
    docs = RevisionedDocs(interloper=("/c.md", {"active": "t3", "sessions": ["t3"]}))
    _seeded(docs, {"/b.md": {"active": "t2", "sessions": ["t2"]}})

    SessionLinks(docs).activate("/a.md", "t1")

    assert _stored(docs, WORKBENCH_CHATS) == {
        "/b.md": {"active": "t2", "sessions": ["t2"]},
        "/c.md": {"active": "t3", "sessions": ["t3"]},
        "/a.md": {"active": "t1", "sessions": ["t1"]},
    }
