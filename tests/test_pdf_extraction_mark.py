"""The document list names the PDF each extraction was made from, and never takes a user's Markdown for one."""

from functools import partial

import pytest

from backend.routes import documents, file_attach
from backend.routes.deps import (
    get_architecture_store,
    get_asset_store,
    get_document_store,
    get_extraction_publisher,
    get_file_roots,
    get_project_store,
)
import config
from lib.content import document_service
from lib.content.architecture_workspace import ArchitectureStore
from lib.content.attachment_materialize import sync_library_pdf
from lib.content.chat_store import ChatStore
from lib.content.document_service import DocumentScope, add_extraction
from lib.content.project_rename import PostgresKeyRelocator, PostgresProjectRenamer
from lib.content.project_store import ProjectStore
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_roots_repository import PostgresFileRootRepository
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.data_store import write_text
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import library_markdown
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database", "documents_root")

PDF = "project/thesis/document/paper.pdf"
MARKDOWN = "project/thesis/document/paper.md"
EXTRACTED = "# Extracted\n"


class Library:
    """One user's projects "Thesis" and "Other", the first listing a stored PDF."""

    def __init__(self, scope, workbench_root):
        self.docs = PostgresDataStore(scope)
        self.roots = FileRoots(repository=PostgresFileRootRepository(scope))
        self.assets = AssetStore(scope)
        renamer = PostgresProjectRenamer(scope, has_host_access=True)
        self.projects = ProjectStore(ChatStore(data_store=self.docs), rename=renamer.rename)
        self.relocate = PostgresKeyRelocator(scope).relocate
        self.workbench_root = workbench_root
        for name in ("Thesis", "Other"):
            self.projects.create_project(name)
        self.docs.write_bytes(PDF, b"%PDF")
        self.projects.add_file("thesis", PDF)

    def extractions(self, slug="thesis"):
        """`{markdown path: PDF path}` as the document list of *slug* tells it."""
        client = route_client(documents.router, overrides={
            get_project_store: self.projects,
            get_document_store: self.docs,
            get_asset_store: self.assets,
            get_architecture_store: ArchitectureStore.for_project(self.docs, slug),
            get_file_roots: None,
        })
        listed = client.get("/api/documents", params={"slug": slug}).json()["documents"]
        return {document["path"]: document["extraction_of"] for document in listed if document["extraction_of"]}

    def upload(self, name, content):
        client = route_client(documents.router, overrides={
            get_project_store: self.projects,
            get_document_store: self.docs,
            get_asset_store: self.assets,
            get_extraction_publisher: None,
        })
        response = client.post("/api/documents/write-binary", params={"slug": "thesis"}, files={"file": (name, content)})
        return response.status_code

    def add_mounted(self, file):
        self.roots.add_root(str(file.parent))
        client = route_client(file_attach.router, overrides={
            get_file_roots: self.roots,
            get_project_store: self.projects,
            get_asset_store: self.assets,
            get_extraction_publisher: partial(add_extraction, self.projects, self.docs),
        })
        response = client.post("/api/fileroots/add-to-project", json={"slug": "thesis", "paths": [str(file)]})
        assert response.status_code == 200

    def rename(self, key, name):
        return document_service.rename(self.projects, self.docs, self.relocate, DocumentScope("thesis"), key, name)[0]

    def move(self, key):
        return document_service.move(
            self.projects, self.docs, self.relocate, key, DocumentScope("thesis"), DocumentScope("other"),
        )

    def open_in_workbench(self, key):
        folder = self.workbench_root / "markdown" / "thesis" / "paper"
        folder.mkdir(parents=True)
        return str(document_service.move_to_folder(self.projects, self.docs, self.relocate, key, folder))


@pytest.fixture
def library(postgres_pool, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKBENCH", tmp_path / "workbench")
    return Library(UserScope(postgres_pool, create_user(postgres_pool)), tmp_path / "workbench")


def test_an_extraction_stays_its_pdfs_through_renames_and_moves(library):
    add_extraction(library.projects, library.docs, "thesis", PDF, EXTRACTED)
    assert library.extractions() == {MARKDOWN: PDF}

    pdf = library.rename(PDF, "study")
    markdown = library.rename(MARKDOWN, "notes")
    assert library.extractions() == {markdown: pdf}

    on_disk = library.open_in_workbench(markdown)
    assert library.extractions() == {on_disk: pdf}

    library.projects.update_project("thesis", "Dissertation")
    renamed_pdf = pdf.replace("project/thesis/", "project/dissertation/")
    renamed_markdown = on_disk.replace("/thesis/", "/dissertation/")
    assert library.extractions("dissertation") == {renamed_markdown: renamed_pdf}


def test_an_extraction_moved_with_its_pdf_to_another_project_stays_its_pdfs(library):
    add_extraction(library.projects, library.docs, "thesis", PDF, EXTRACTED)

    pdf = library.move(PDF)
    markdown = library.move(MARKDOWN)

    assert library.extractions("other") == {markdown: pdf}


def test_a_pdf_whose_markdown_is_cached_keeps_its_edited_extraction(library, tmp_path):
    pdf = tmp_path / "study.pdf"
    pdf.write_bytes(b"%PDF")
    sync_library_pdf(library.assets, pdf.name, pdf.read_bytes())
    library.assets.write("mineru_markdown", library_markdown("study"), EXTRACTED.encode())
    markdown = "project/thesis/document/study.md"

    library.add_mounted(pdf)
    write_text(library.docs, markdown, "# Edited\n")

    assert library.extractions() == {markdown: str(pdf)}


def test_an_extraction_finished_after_its_pdf_moved_is_still_its_pdfs(library):
    library.assets.write("mineru_markdown", library_markdown("paper"), EXTRACTED.encode())
    pdf_on_disk = library.open_in_workbench(PDF)

    add_extraction(library.projects, library.docs, "thesis", PDF, EXTRACTED)

    assert library.extractions() == {MARKDOWN: pdf_on_disk}


def test_a_markdown_file_that_existed_before_the_extraction_is_not_one(library):
    write_text(library.docs, MARKDOWN, "# My notes\n")
    library.assets.write("mineru_markdown", library_markdown("paper"), EXTRACTED.encode())

    add_extraction(library.projects, library.docs, "thesis", PDF, EXTRACTED)

    assert library.extractions() == {}


def test_an_upload_named_like_an_extraction_is_refused_and_it_stays_marked(library):
    add_extraction(library.projects, library.docs, "thesis", PDF, EXTRACTED)

    assert library.upload("paper.md", b"# My notes\n") == 409

    assert library.extractions() == {MARKDOWN: PDF}


@pytest.mark.parametrize("is_opened", [False, True], ids=["stored", "on disk"])
def test_an_unmarked_extraction_counts_while_its_text_is_the_librarys(library, is_opened):
    write_text(library.docs, MARKDOWN, EXTRACTED)
    library.projects.add_file("thesis", MARKDOWN)
    library.assets.write("mineru_markdown", library_markdown("paper"), EXTRACTED.encode())
    markdown = library.open_in_workbench(MARKDOWN) if is_opened else MARKDOWN
    assert library.extractions() == {markdown: PDF}

    library.assets.write("mineru_markdown", library_markdown("paper"), b"# Other text\n")

    assert library.extractions() == {}
