"""Tests of the workbench: preparing, creating, promoting and naming documents, and pasting images."""

from datetime import datetime
import json

import pytest

from backend.identity import get_request_identity
from backend.routes import workbench as workbench_route
from backend.routes.deps import (
    get_asset_store,
    get_disk_files,
    get_document_store,
    get_file_roots,
    get_project_store,
    get_relocate,
)
import config
from lib.content import attachment_materialize
from lib.content.chat_store import ChatStore
from lib.content.project_store import ProjectStore
from lib.content.workbench_links import Link, SessionLinks
from lib.host_files import latex, latex_templates
from lib.host_files.disk_files import DiskFiles
from lib.storage.data_store import StorageConflictError
from lib.storage.storage_namespace import WORKBENCH_CHATS
from tests.support.file_roots import mounted_roots
from tests.support.latex_templates import PRESENTATION_SOURCE, template_sets_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.scope import RecordingScope
from tests.support.stores import MemoryAssetStore, MemoryDataStore, MirroringAssets, StoredAsset
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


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
def docs():
    return MemoryDataStore()


@pytest.fixture
def projects(docs):
    projects = ProjectStore(ChatStore(data_store=docs), rename=lambda *_: None)
    projects.create_project("Thesis")
    return projects


@pytest.fixture
def scope():
    return RecordingScope()


def workbench_client(projects, docs, roots, relocate=None, host_access=True, assets=None, scope=None):
    """A workbench route client for *projects* and *docs* that reaches *roots*."""

    def relocate_to_disk(old: str, new: str) -> None:
        """Like `PostgresKeyRelocator.relocate` for a disk path: project lists point at it, the stored row goes."""
        for project in projects.list_projects():
            projects.replace_file(project["slug"], old, new)
        docs.delete(old)

    overrides = {
        get_request_identity: request_identity(has_host_access=host_access),
        get_file_roots: roots,
        get_project_store: projects,
        get_document_store: docs,
        get_relocate: relocate or relocate_to_disk,
        get_asset_store: assets or MemoryAssetStore(),
        get_disk_files: DiskFiles(roots, scope or RecordingScope()),
    }
    return route_client(workbench_route.router, overrides=overrides)


@pytest.fixture
def client(root, vault, docs, projects, scope):
    return workbench_client(projects, docs, mounted_roots(vault, root), scope=scope)


@pytest.fixture
def documents(tmp_path, monkeypatch):
    documents = tmp_path / "Documents"
    monkeypatch.setattr(config, "DOCUMENTS", documents)
    return documents


def test_a_stored_pdf_is_read_from_its_library_copy_on_disk_and_never_moved(root, vault, docs, projects, documents):
    assets = MirroringAssets()
    assets.assets["PDFs/paper.pdf"] = StoredAsset("PDFs/paper.pdf", b"%PDF-1", "pdf", "application/pdf")
    client = workbench_client(projects, docs, mounted_roots(vault, root), assets=assets)

    prepared = client.post("/api/workbench/prepare", json={"path": "PDFs/paper.pdf"}).json()
    assert prepared == {"path": str(documents / "PDFs" / "paper.pdf"), "kind": "pdf"}
    assert (documents / "PDFs" / "paper.pdf").read_bytes() == b"%PDF-1"
    assert "PDFs/paper.pdf" in assets.assets

    # An existing copy is read as it is
    assets.read_keys.clear()
    assert client.post("/api/workbench/prepare", json={"path": "PDFs/paper.pdf"}).json()["path"] == prepared["path"]
    assert assets.read_keys == []
    assert client.post("/api/workbench/prepare", json={"path": "PDFs/missing.pdf"}).status_code == 404


def test_preparing_a_project_pdf_puts_its_own_bytes_on_disk_not_its_namesakes(root, vault, docs, projects, documents, monkeypatch):
    monkeypatch.setattr(attachment_materialize, "DOCUMENTS", documents)
    projects.create_project("Lecture")
    assets = MirroringAssets()
    for slug, content in (("thesis", b"%PDF thesis"), ("lecture", b"%PDF lecture")):
        key = f"project/{slug}/document/slides.pdf"
        docs.write_bytes(key, content)
        projects.add_file(slug, key)
        attachment_materialize.sync_library_pdf(assets, "slides.pdf", content)
    client = workbench_client(projects, docs, mounted_roots(vault, root), assets=assets)

    prepared = client.post("/api/workbench/prepare", json={"path": "project/thesis/document/slides.pdf"}).json()

    assert prepared == {"path": str(documents / "PDFs" / "slides.pdf"), "kind": "pdf"}
    assert (documents / "PDFs" / "slides.pdf").read_bytes() == b"%PDF thesis"


@pytest.mark.parametrize(
    ("name", "kind"),
    [("slides.pdf", "pdf"), ("repo/README.md", "markdown"), ("board.canvas", "canvas"), ("refs.bib", "latex")],
    ids=["pdf", "markdown", "canvas", "supporting-latex-file"],
)
def test_prepare_leaves_a_mounted_file_in_place(client, vault, name, kind):
    source = vault / name
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(b"mine")

    response = client.post("/api/workbench/prepare", json={"path": str(source)})

    assert response.json() == {"path": str(source), "kind": kind}
    assert source.read_bytes() == b"mine"


def test_prepare_moves_a_stored_project_file_into_its_folder(client, root, docs, projects):
    key = "project/thesis/document/paper.tex"
    docs.write_bytes(key, b"\\documentclass{article}")
    projects.add_file("thesis", key)

    response = client.post("/api/workbench/prepare", json={"path": key})

    source = root / "latex" / "thesis" / "paper" / "paper.tex"
    assert response.json() == {"path": str(source), "kind": "latex"}
    assert source.read_bytes() == b"\\documentclass{article}"
    assert projects.list_files("thesis") == [str(source)]
    assert not docs.exists(key)


def test_prepare_refuses_notes_and_keeps_them_stored(client, root, docs):
    docs.write_bytes("note/idea.md", b"# Idea")

    assert client.post("/api/workbench/prepare", json={"path": "note/idea.md"}).status_code == 400
    assert docs.read_bytes("note/idea.md")[0] == b"# Idea"
    assert not root.exists()


def test_prepare_refuses_a_workbench_folder_outside_the_allowed_roots(root, vault, docs, projects):
    key = "project/thesis/document/paper.tex"
    docs.write_bytes(key, b"stored")
    projects.add_file("thesis", key)
    client = workbench_client(projects, docs, mounted_roots(vault))

    assert client.post("/api/workbench/prepare", json={"path": key}).status_code == 403
    assert docs.read_bytes(key)[0] == b"stored"
    assert projects.list_files("thesis") == [key]
    assert not root.exists()


def test_prepare_removes_the_folders_it_made_when_the_move_fails(root, vault, docs, projects):
    key = "project/thesis/document/plan.md"
    docs.write_bytes(key, b"stored")
    projects.add_file("thesis", key)

    def relocate(old: str, new: str) -> None:
        raise StorageConflictError(old)

    client = workbench_client(projects, docs, mounted_roots(vault, root), relocate=relocate)
    root.mkdir()
    assert client.post("/api/workbench/prepare", json={"path": key}).status_code == 409
    assert docs.read_bytes(key)[0] == b"stored"
    assert list(root.iterdir()) == []


def test_prepare_refuses_a_taken_file_name_and_keeps_the_stored_document(client, root, docs, projects):
    key = "project/thesis/document/plan.md"
    docs.write_bytes(key, b"stored")
    projects.add_file("thesis", key)
    taken = root / "markdown" / "thesis" / "plan" / "plan.md"
    taken.parent.mkdir(parents=True)
    taken.write_text("on disk", encoding="utf-8")

    assert client.post("/api/workbench/prepare", json={"path": key}).status_code == 409
    assert taken.read_text(encoding="utf-8") == "on disk"
    assert docs.read_bytes(key)[0] == b"stored"
    assert projects.list_files("thesis") == [key]


def test_prepare_answers_the_resolved_absolute_path(client, root, vault):
    source = vault / "repo" / "README.md"
    source.parent.mkdir()
    source.write_text("# Repo", encoding="utf-8")
    (vault / "link.md").symlink_to(source)

    for spelling in (vault / "repo" / ".." / "repo" / "README.md", vault / "link.md"):
        response = client.post("/api/workbench/prepare", json={"path": str(spelling)})
        assert response.json()["path"] == str(source.resolve())
    assert client.post("/api/workbench/prepare", json={"path": "/etc/hostname.md"}).status_code == 403


def test_prepare_refuses_unknown_documents_and_kinds(client, vault, docs, projects):
    docs.write_bytes("project/thesis/document/a.csv", b"a,b")
    projects.add_file("thesis", "project/thesis/document/a.csv")
    other = vault / "notes.txt"
    other.write_text("x", encoding="utf-8")

    def status(path: str) -> int:
        return client.post("/api/workbench/prepare", json={"path": path}).status_code

    assert status("project/thesis/document/a.csv") == 400
    assert status(str(other)) == 400
    assert status("project/thesis/document/missing.md") == 404
    assert status("../x.md") == 400
    assert docs.exists("project/thesis/document/a.csv")


def test_create_writes_a_new_document_into_its_folder_and_lists_it(client, root, projects):
    response = client.post("/api/workbench/create", json={"slug": "thesis", "name": "paper.tex"})

    source = root / "latex" / "thesis" / "paper" / "paper.tex"
    assert response.json() == {"path": str(source)}
    assert source.read_text(encoding="utf-8") == latex.NEW_DOCUMENT
    assert projects.list_files("thesis") == [str(source)]

    created = client.post("/api/workbench/create", json={"slug": "thesis", "name": "plan.md"}).json()["path"]
    assert (root / "markdown" / "thesis" / "plan" / "plan.md").read_text(encoding="utf-8") == ""
    assert created == str(root / "markdown" / "thesis" / "plan" / "plan.md")


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"slug": "thesis", "name": "paper.pdf"}, 400),
        ({"slug": "thesis", "name": "refs.bib"}, 400),
        ({"slug": "thesis", "name": "a/b.tex"}, 400),
        ({"slug": "thesis", "name": "pa\x00per.tex"}, 400),
        ({"slug": "thesis", "name": "pa\nper.md"}, 400),
        ({"slug": "missing", "name": "paper.tex"}, 404),
    ],
)
def test_create_refuses_bad_names_and_unknown_projects(client, root, body, status):
    assert client.post("/api/workbench/create", json=body).status_code == status
    assert not (root / "latex").exists()


@pytest.mark.parametrize(
    "file_name", ["paper.tex", "test.tex"], ids=["existing-document-is-not-overwritten", "leftover-folder-is-not-adopted"]
)
def test_create_into_an_existing_folder_conflicts_and_writes_nothing(client, root, projects, file_name):
    folder = root / "latex" / "thesis" / "paper"
    (folder / "imgs").mkdir(parents=True)
    (folder / file_name).write_text("mine", encoding="utf-8")

    assert client.post("/api/workbench/create", json={"slug": "thesis", "name": "paper.tex"}).status_code == 409

    assert sorted(path.name for path in folder.iterdir()) == ["imgs", file_name]
    assert (folder / file_name).read_text(encoding="utf-8") == "mine"
    assert projects.list_files("thesis") == []


def test_create_with_a_template_writes_a_presentation_folder_and_lists_the_folder(client, root, projects, template_sets):
    response = client.post("/api/workbench/create", json={"slug": "thesis", "name": "deck.tex", "template": "demo"})

    folder = root / "latex" / "thesis" / "deck"
    assert response.json() == {"path": str(folder / "main.tex")}
    assert sorted(path.name for path in folder.iterdir()) == ["beamerthemedemo.sty", "imgs", "main.tex"]
    assert (folder / "main.tex").read_bytes() == (template_sets / "demo" / "skeleton.tex").read_bytes()
    assert (folder / "beamerthemedemo.sty").read_bytes() == (template_sets / "demo" / "beamerthemedemo.sty").read_bytes()
    assert list((folder / "imgs").iterdir()) == []
    assert projects.list_files("thesis") == [str(folder)]


def test_create_with_the_shipped_presentation_template_starts_from_its_skeleton(client, root):
    theme = latex_templates.template_set("presentation").name
    path = client.post("/api/workbench/create", json={"slug": "thesis", "name": "deck.tex", "template": theme}).json()["path"]

    assert path == str(root / "latex" / "thesis" / "deck" / "main.tex")
    assert latex_templates.presentation_theme(root / "latex" / "thesis" / "deck" / "main.tex").name == theme


def test_create_with_a_document_template_copies_its_files_and_is_no_presentation(client, root, projects, template_sets):
    response = client.post("/api/workbench/create", json={"slug": "thesis", "name": "offer.tex", "template": "letter"})

    folder = root / "latex" / "thesis" / "offer"
    assert response.json() == {"path": str(folder / "main.tex")}
    assert sorted(path.name for path in folder.iterdir()) == ["imgs", "main.tex", "sender.lco"]
    assert latex_templates.presentation_theme(folder / "main.tex") is None


@pytest.mark.parametrize(
    "body",
    [
        {"slug": "thesis", "name": "deck.tex", "template": "broken"},
        {"slug": "thesis", "name": "deck.tex", "template": "../sets/demo"},
        {"slug": "thesis", "name": "deck.tex", "template": ""},
        {"slug": "thesis", "name": "deck.md", "template": "demo"},
    ],
)
def test_create_refuses_unknown_templates_and_templates_for_markdown(client, root, projects, template_sets, body):
    assert client.post("/api/workbench/create", json=body).status_code == 400
    assert not root.exists()
    assert projects.list_files("thesis") == []


@pytest.mark.parametrize("template", [{}, {"template": "demo"}], ids=["plain-document", "from-a-template"])
def test_create_removes_everything_when_listing_fails(client, root, projects, template_sets, monkeypatch, template):
    def fail(slug: str, path: str) -> None:
        raise StorageConflictError(slug)

    monkeypatch.setattr(projects, "add_file", fail)
    with pytest.raises(StorageConflictError):
        client.post("/api/workbench/create", json={"slug": "thesis", "name": "deck.tex", **template})
    assert not (root / "latex").exists()


def test_a_failed_create_keeps_the_folders_that_existed_before(client, root, projects, template_sets, monkeypatch):
    project = root / "latex" / "thesis"
    project.mkdir(parents=True)
    (project / "other.tex").write_text("mine", encoding="utf-8")

    def fail(slug: str, path: str) -> None:
        raise StorageConflictError(slug)

    monkeypatch.setattr(projects, "add_file", fail)
    with pytest.raises(StorageConflictError):
        client.post("/api/workbench/create", json={"slug": "thesis", "name": "deck.tex", "template": "demo"})
    assert [path.name for path in project.iterdir()] == ["other.tex"]


def test_a_bare_session_id_stored_before_session_lists_reads_as_one_active_session(docs):
    store_links(docs, {"/a.md": "old"})
    assert SessionLinks(docs).activate("/a.md", "new") == Link("new", ("old", "new"))
    assert stored_links(docs) == {"/a.md": {"active": "new", "sessions": ["old", "new"]}}


def test_sessions_of_a_moved_file_name_it_again_until_each_was_told(docs):
    store_links(docs, {"/b.md": {"active": "s2", "sessions": ["s1", "s2"], "moved": ["s1", "s2"]}})
    links = SessionLinks(docs)

    # Switching sessions keeps what each still has to be told
    assert links.activate("/b.md", "s1").moved == ("s1", "s2")
    assert links.inform("/b.md", "s1") == Link("s1", ("s1", "s2"), ("s2",))
    links.inform("/b.md", "s2")
    assert stored_links(docs) == {"/b.md": {"active": "s1", "sessions": ["s1", "s2"]}}


@pytest.mark.parametrize("stored", [b'{"/a.md": ', b'["/a.md"]'], ids=["malformed", "no-mapping"])
def test_a_links_file_that_cannot_be_read_is_not_overwritten(docs, stored):
    docs.write_bytes(WORKBENCH_CHATS, stored)

    with pytest.raises(ValueError):
        SessionLinks(docs).activate("/b.md", "new")

    assert docs.read_bytes(WORKBENCH_CHATS)[0] == stored


def test_a_stored_canvas_prepares_in_place(client, docs):
    key = "project/thesis/document/board.canvas"
    docs.write_bytes(key, b"{}")

    assert client.post("/api/workbench/prepare", json={"path": key}).json() == {"path": key, "kind": "canvas"}
    assert client.post("/api/workbench/prepare", json={"path": "project/thesis/document/gone.canvas"}).status_code == 404
    assert docs.read_bytes(key)[0] == b"{}"


@pytest.mark.parametrize(
    ("method", "url", "request_args"),
    [
        ("post", "/api/workbench/prepare", {"json": {"path": "project/thesis/document/paper.tex"}}),
        ("post", "/api/workbench/create", {"json": {"slug": "thesis", "name": "paper.tex"}}),
    ],
)
def test_logins_without_host_access_are_refused(root, vault, docs, projects, method, url, request_args):
    key = "project/thesis/document/paper.tex"
    docs.write_bytes(key, b"stored")
    projects.add_file("thesis", key)
    client = workbench_client(projects, docs, mounted_roots(vault, root), host_access=False)

    assert getattr(client, method)(url, **request_args).status_code == 403
    assert docs.read_bytes(key)[0] == b"stored"
    assert not root.exists()


def listed_latex(root, projects, stem, slug="thesis", name=None):
    """A project's LaTeX file `<root>/latex/<slug>/<stem>/<stem>.tex`, listed in project *slug* (shown as *name*)."""
    source = root / "latex" / slug / stem / f"{stem}.tex"
    source.parent.mkdir(parents=True)
    source.write_text(latex.NEW_DOCUMENT, encoding="utf-8")
    projects.add_file(slug, str(source))
    if name:
        projects.set_file_name(slug, str(source), name)
    return source


def promote(client, path, slug="thesis"):
    return client.post("/api/workbench/promote", json={"slug": slug, "path": str(path)})


def test_promoting_replaces_the_entry_by_its_folder_in_place_for_good(client, root, projects, docs):
    projects.add_file("thesis", "/vault/a.md")
    paper = listed_latex(root, projects, "paper")
    other = listed_latex(root, projects, "other")

    promoted = promote(client, paper)

    assert promoted.json() == {"folder": str(paper.parent)}
    assert projects.list_named_files("thesis") == [("/vault/a.md", "a.md"), (str(other), "other.tex"), (str(paper.parent), "paper")]
    assert paper.is_file()
    assert promote(client, paper).status_code == 404


@pytest.mark.parametrize(("shown", "promoted"), [("Paper.tex", "Paper"), ("Draft 2", "Draft 2")])
def test_promoting_drops_a_tex_suffix_from_the_display_name_only(client, root, projects, shown, promoted):
    paper = listed_latex(root, projects, "paper", name=shown)

    promote(client, paper)

    assert projects.list_named_files("thesis") == [(str(paper.parent), promoted)]


def test_promoting_refuses_what_is_not_a_listed_project_document_in_its_own_folder(client, root, vault, projects):
    projects.create_project("Other")
    unlisted = root / "latex" / "thesis" / "paper" / "paper.tex"
    unlisted.parent.mkdir(parents=True)
    unlisted.write_text("x", encoding="utf-8")
    mounted = vault / "paper.tex"
    mounted.write_text("x", encoding="utf-8")
    foreign = listed_latex(root, projects, "foreign", slug="other")
    markdown = root / "markdown" / "thesis" / "plan" / "plan.md"
    markdown.parent.mkdir(parents=True)
    markdown.write_text("x", encoding="utf-8")
    projects.add_file("thesis", str(mounted))
    projects.add_file("thesis", str(markdown))
    projects.add_file("thesis", str(foreign))

    assert promote(client, unlisted).status_code == 404
    assert promote(client, root / "latex" / "thesis" / "paper", slug="missing").status_code == 404
    for path in (mounted, markdown, foreign):
        assert promote(client, path).status_code == 400, path
    assert len(projects.list_files("thesis")) == 3


def test_promoting_a_file_whose_folder_is_already_listed_conflicts(client, root, projects):
    paper = listed_latex(root, projects, "paper")
    projects.add_file("thesis", str(paper.parent))

    assert promote(client, paper).status_code == 409
    assert str(paper) in projects.list_files("thesis")


def test_promoting_a_renamed_tex_in_its_folder_succeeds(client, root, projects):
    renamed = root / "latex" / "thesis" / "test2" / "test.tex"
    renamed.parent.mkdir(parents=True)
    renamed.write_text("x", encoding="utf-8")
    projects.add_file("thesis", str(renamed))

    assert promote(client, renamed).json() == {"folder": str(renamed.parent)}
    assert projects.list_files("thesis") == [str(renamed.parent)]


def tex_project(root):
    """The folder `<root>/latex/thesis/paper` with a root, a chapter pointing at it and a bibliography."""
    folder = root / "latex" / "thesis" / "paper"
    (folder / "sections").mkdir(parents=True)
    (folder / "paper.tex").write_text(latex.NEW_DOCUMENT, encoding="utf-8")
    (folder / "sections" / "intro.tex").write_text("% !TEX root = ../paper.tex\nIntro\n", encoding="utf-8")
    (folder / "refs.bib").write_text("@book{a}", encoding="utf-8")
    return folder


def store_links(docs, links):
    docs.write_bytes(WORKBENCH_CHATS, json.dumps(links).encode(), expected=None)


def stored_links(docs):
    return json.loads(docs.read_bytes(WORKBENCH_CHATS)[0])


def session_of(docs, roots, path):
    link = SessionLinks(docs).of(str(path), roots)
    return {"session_id": link.active, "session_ids": list(link.sessions), "moved": list(link.moved)}


def test_a_folder_adopts_the_sessions_of_its_files_merged_with_the_roots_active_one_once(root, vault, docs):
    folder = tex_project(root)
    store_links(
        docs,
        {
            str(folder / "sections" / "intro.tex"): {"active": "c2", "sessions": ["c1", "c2"], "moved": ["c1"]},
            "/elsewhere.md": "keep",
            str(folder / "refs.bib"): {"active": "b1", "sessions": ["b1"]},
            str(folder / "paper.tex"): {"active": "p1", "sessions": ["c1", "p1", "p2"], "moved": ["p2", "c1"]},
            str(folder / "notes.md"): "markdown stays",
        },
    )

    adopted = session_of(docs, mounted_roots(vault, root), folder)

    assert adopted == {"session_id": "p1", "session_ids": ["c1", "c2", "b1", "p1", "p2"], "moved": ["c1", "p2"]}
    assert stored_links(docs) == {
        "/elsewhere.md": "keep",
        str(folder / "notes.md"): "markdown stays",
        str(folder): {"active": "p1", "sessions": ["c1", "c2", "b1", "p1", "p2"], "moved": ["c1", "p2"]},
    }
    assert session_of(docs, mounted_roots(vault, root), folder) == adopted


def test_a_folder_without_its_root_among_the_links_takes_the_first_files_active_session(root, vault, docs):
    folder = tex_project(root)
    store_links(
        docs,
        {
            str(folder / "sections" / "intro.tex"): {"active": "c1", "sessions": ["c1"]},
            str(folder / "refs.bib"): {"active": "b1", "sessions": ["b1"]},
        },
    )

    assert session_of(docs, mounted_roots(vault, root), folder) == {"session_id": "c1", "session_ids": ["c1", "b1"], "moved": []}


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


class FixedClock:
    """Stands in for `datetime` in the image route: it is always the same second."""

    @staticmethod
    def now():
        return datetime(2026, 1, 2, 3, 4, 5)


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(workbench_route, "datetime", FixedClock)
    return "img-20260102-030405.png"


def paste(client, path, content=PNG):
    return client.post("/api/workbench/image", params={"path": str(path)}, files={"file": ("clip.png", content, "image/png")})


def test_a_pasted_image_goes_into_imgs_of_the_project_folder_whatever_file_it_is_pasted_in(client, root, scope, clock):
    folder = tex_project(root)

    stored = paste(client, folder / "sections" / "intro.tex")

    image = folder / "imgs" / clock
    assert stored.json() == (
        {
            "path": str(image),
            "placeholder_path": f"imgs/{clock}",
            "reference": rf"\includegraphics[width=\linewidth]{{imgs/{clock}}}",
            "changed": [],
        }
    )
    assert image.read_bytes() == PNG
    assert scope.changes == [{"kind": "document", "key": str(image), "operation": "write"}]


def test_pasting_into_a_root_without_graphicx_adds_it_and_reports_the_root(client, root, scope, clock):
    folder = tex_project(root)
    source = folder / "paper.tex"
    source.write_text("\\documentclass{article}\n\\begin{document}\n\\end{document}\n", encoding="utf-8")

    stored = paste(client, folder / "sections" / "intro.tex").json()

    image = folder / "imgs" / clock
    assert stored["changed"] == [str(source)]
    assert source.read_text(encoding="utf-8") == (
        "\\documentclass{article}\n\\usepackage{graphicx}\n\\begin{document}\n\\end{document}\n"
    )
    assert scope.changes == [
        {"kind": "document", "key": str(image), "operation": "write"},
        {"kind": "document", "key": str(source), "operation": "write"},
    ]


def test_a_presentation_references_a_pasted_image_by_its_theme_and_keeps_its_root(client, root, scope, clock, template_sets):
    folder = root / "latex" / "thesis" / "deck"
    folder.mkdir(parents=True)
    (folder / "main.tex").write_text(PRESENTATION_SOURCE, encoding="utf-8")

    stored = paste(client, folder / "main.tex").json()

    assert stored == (
        {
            "path": str(folder / "imgs" / clock),
            "placeholder_path": f"imgs/{clock}",
            "reference": rf"\demoimage{{imgs/{clock}}}",
            "changed": [],
        }
    )
    assert (folder / "main.tex").read_text(encoding="utf-8") == PRESENTATION_SOURCE
    assert scope.changes == [{"kind": "document", "key": str(folder / "imgs" / clock), "operation": "write"}]


def test_a_pasted_image_of_a_markdown_file_sits_next_to_it_with_a_markdown_reference(client, root, vault, clock):
    plan = root / "markdown" / "thesis" / "plan" / "plan.md"
    plan.parent.mkdir(parents=True)
    plan.write_text("", encoding="utf-8")

    stored = paste(client, plan)

    assert stored.json() == (
        {
            "path": str(plan.parent / "imgs" / clock),
            "placeholder_path": f"imgs/{clock}",
            "reference": f"![](imgs/{clock})",
            "changed": [],
        }
    )
    assert (plan.parent / "imgs" / clock).read_bytes() == PNG


def test_a_pasted_image_is_never_overwritten(client, root, scope, clock):
    folder = tex_project(root)
    (folder / "imgs").mkdir()
    (folder / "imgs" / clock).write_bytes(b"mine")

    assert paste(client, folder / "paper.tex").status_code == 409
    assert (folder / "imgs" / clock).read_bytes() == b"mine" and scope.changes == []


@pytest.mark.parametrize("content", [b"GIF89a" + b"\x00" * 24, b""])
def test_only_png_images_are_stored(client, root, scope, clock, content):
    folder = tex_project(root)

    assert paste(client, folder / "paper.tex", content).status_code == 400
    assert not (folder / "imgs").exists() and scope.changes == []


def test_an_image_over_the_size_limit_is_refused(client, root, clock, monkeypatch):
    folder = tex_project(root)
    monkeypatch.setattr(workbench_route, "_MAX_IMAGE_BYTES", len(PNG))

    assert paste(client, folder / "paper.tex", PNG + b"\x00").status_code == 413
    assert paste(client, folder / "paper.tex").status_code == 200


def test_images_are_pasted_into_existing_tex_and_markdown_files_inside_the_roots_only(client, root, vault, tmp_path, clock):
    folder = tex_project(root)
    outside = tmp_path / "outside.tex"
    outside.write_text("x", encoding="utf-8")
    pdf = vault / "slides.pdf"
    pdf.write_bytes(b"%PDF-1")

    assert paste(client, folder / "missing.tex").status_code == 404
    assert paste(client, outside).status_code == 403
    assert paste(client, pdf).status_code == 400


@pytest.fixture
def drawn(monkeypatch):
    """The image formats asked for; the images are faked."""
    formats = []

    async def render(figure, image_format):
        formats.append(image_format)
        return f"{image_format} of {figure['data']}".encode()

    monkeypatch.setattr(workbench_route.plot_image, "render", render)
    return formats


def insert_plot(client, path, plot="note/Größe: Sine.plot.json"):
    return client.post("/api/workbench/plot", json={"path": str(path), "plot": plot})


def test_a_saved_plot_goes_into_a_latex_project_as_pdf(client, root, docs, drawn, clock):
    docs.write_bytes("note/Größe: Sine.plot.json", b'{"data": []}')
    folder = tex_project(root)

    stored = insert_plot(client, folder / "sections" / "intro.tex").json()

    assert drawn == ["pdf"]
    assert stored["reference"] == r"\includegraphics[width=\linewidth]{imgs/groe-sine-20260102-030405.pdf}"
    assert (folder / "imgs" / "groe-sine-20260102-030405.pdf").read_bytes() == b"pdf of []"


def test_a_saved_plot_goes_into_a_markdown_file_as_png(client, root, docs, drawn, clock):
    docs.write_bytes("note/Größe: Sine.plot.json", b'{"data": []}')
    plan = root / "markdown" / "thesis" / "plan" / "plan.md"
    plan.parent.mkdir(parents=True)
    plan.write_text("", encoding="utf-8")

    assert insert_plot(client, plan).json()["reference"] == "![](imgs/groe-sine-20260102-030405.png)"
    assert drawn == ["png"]


def test_a_plot_on_disk_is_inserted_from_inside_the_roots_only(client, root, vault, tmp_path, drawn, clock):
    source = tex_project(root) / "sections" / "intro.tex"
    for folder in (vault, tmp_path):
        (folder / "Sine.plot.json").write_text('{"data": []}', encoding="utf-8")

    assert insert_plot(client, source, str(tmp_path / "Sine.plot.json")).status_code == 403
    assert insert_plot(client, source, str(vault / "gone.plot.json")).status_code == 404
    assert drawn == []
    stored = insert_plot(client, source, str(vault / "Sine.plot.json")).json()
    assert stored["reference"] == r"\includegraphics[width=\linewidth]{imgs/sine-20260102-030405.pdf}"


@pytest.mark.parametrize(
    ("plot", "content", "status"),
    [("note/a.md", b"{}", 400), ("note/gone.plot.json", None, 404), ("note/list.plot.json", b"[]", 422)],
)
def test_what_is_no_saved_plot_is_refused_before_anything_is_drawn(client, root, docs, drawn, plot, content, status):
    if content is not None:
        docs.write_bytes(plot, content)
    folder = tex_project(root)

    assert insert_plot(client, folder / "sections" / "intro.tex", plot).status_code == status
    assert drawn == []
    assert not (folder / "imgs").exists()


@pytest.mark.parametrize(
    ("width", "height", "size"),
    [(900, 300, r"\linewidth"), (280, 200, r"0.50\linewidth"), (280, 1000, r"0.34\linewidth")],
    ids=["wide", "small", "tall"],
)
def test_a_diagram_goes_into_a_latex_project_as_a_pdf_that_fits_the_page(client, root, clock, monkeypatch, width, height, size):
    async def print_diagram(svg, width, height):
        return svg.encode()

    monkeypatch.setattr(workbench_route.plot_image, "print_diagram", print_diagram)
    folder = tex_project(root)
    body = {"path": str(folder / "sections" / "intro.tex"), "name": "My Flow", "svg": "<svg/>", "width": width, "height": height}

    stored = client.post("/api/workbench/diagram", json=body).json()

    assert stored["reference"] == rf"\includegraphics[width={size}]{{imgs/my-flow-20260102-030405.pdf}}"
    assert (folder / "imgs" / "my-flow-20260102-030405.pdf").read_bytes() == b"<svg/>"
    assert client.post("/api/workbench/diagram", json=body | {"width": 0}).status_code == 422
