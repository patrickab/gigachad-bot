"""The document and architecture write routes keep what a save made from an older text has not seen."""

import pytest

from backend.routes import architecture, documents
from backend.routes.deps import get_architecture_store, get_asset_store, get_document_store, get_project_store
from lib.content import c4_service
from lib.content.architecture_workspace import ArchitectureStore
from lib.content.c4_service import ApplyResult, C4Model
from lib.content.chat_store import ChatStore
from lib.content.project_rename import PostgresProjectRenamer
from lib.content.project_store import ProjectStore
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.data_store import read_text, write_text
from lib.storage.postgres_data_store import PostgresDataStore
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database", "documents_root")

BASE = "one\ntwo\nthree\nfour\n"
MINE = "one mine\ntwo\nthree\nfour\n"
APART = "one\ntwo\nthree\nfour theirs\n"
MERGED = "one mine\ntwo\nthree\nfour theirs\n"
SAME_LINES = "one theirs\ntwo\nthree\nfour\n"


class Target:
    """One stored text and the route request that saves it."""

    def __init__(self, client, docs, key, method, url, body):
        self.client, self.docs, self.key = client, docs, key
        self.method, self.url, self.body = method, url, body
        # The keys whose read can be the last one before the write
        self.read_keys = {key}

    def store(self, text):
        write_text(self.docs, self.key, text)

    def stored(self):
        return read_text(self.docs, self.key)[0]

    def save(self, content, **base):
        return self.client.request(self.method, self.url, json={**self.body, "content": content, **base})


@pytest.fixture(params=["project document", "note", "architecture source"])
def target(request, postgres_pool, monkeypatch):
    scope = UserScope(postgres_pool, create_user(postgres_pool))
    docs = PostgresDataStore(scope)
    projects = ProjectStore(ChatStore(data_store=docs), rename=PostgresProjectRenamer(scope, has_host_access=True).rename)
    slug = projects.create_project("Thesis")["slug"]

    async def apply_operations(sources, snapshots, ops, home):
        """The C4 service, accepting every source."""
        return ApplyResult(model=C4Model(errors=[]), snapshots=snapshots, sources=sources, created=[])

    monkeypatch.setattr(c4_service, "apply_operations", apply_operations)
    client = route_client(documents.router, architecture.router, overrides={
        get_project_store: projects,
        get_document_store: docs,
        get_asset_store: AssetStore(scope),
        get_architecture_store: ArchitectureStore.for_project(docs, slug),
    })
    if request.param == "architecture source":
        # The route refuses a project without any source, so one stays while model.c4 is absent
        write_text(docs, f"graph/{slug}/other.c4", "")
        url = f"/api/architecture/{slug}/source"
        architecture_target = Target(client, docs, f"graph/{slug}/model.c4", "PUT", url, {"path": "model.c4"})
        # An absent source is not read itself, its neighbour is
        architecture_target.read_keys.add(f"graph/{slug}/other.c4")
        return architecture_target
    project = slug if request.param == "project document" else ""
    key = f"project/{slug}/document/notes.md" if project else "note/notes.md"
    return Target(client, docs, key, "POST", "/api/documents/write", {"slug": project, "name": "notes.md"})


def test_separate_changes_are_merged(target):
    target.store(APART)

    response = target.save(MINE, base=BASE)

    assert response.status_code == 200
    assert target.stored() == MERGED
    if target.url == "/api/documents/write":
        assert response.json()["content"] == MERGED


def test_changes_of_the_same_lines_are_refused(target):
    target.store(SAME_LINES)

    response = target.save(MINE, base=BASE)

    assert response.status_code == 409
    assert target.stored() == SAME_LINES


@pytest.mark.parametrize("read", [BASE, None], ids=["over a stored text", "over an absent one"])
def test_a_write_landing_during_the_save_is_not_lost(target, monkeypatch, read):
    if read is not None:
        target.store(read)
    read_bytes = target.docs.read_bytes
    landing = [APART]

    def read_then_land(key):
        try:
            return read_bytes(key)
        finally:
            if key in target.read_keys and landing:
                target.store(landing.pop())

    monkeypatch.setattr(target.docs, "read_bytes", read_then_land)

    response = target.save(MINE, base=BASE)

    assert response.status_code == 200
    assert target.stored() == MERGED


def test_a_write_without_base_overwrites(target):
    target.store(SAME_LINES)

    response = target.save(MINE)

    assert response.status_code == 200
    assert target.stored() == MINE
