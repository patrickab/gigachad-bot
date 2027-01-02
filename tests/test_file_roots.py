from collections.abc import Callable
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import UUID

from fastapi.testclient import TestClient
import pytest

from backend.identity import get_request_identity
from backend.routes import documents as documents_route
from backend.routes import file_attach as file_attach_route
from backend.routes import file_git as file_git_route
from backend.routes import file_roots as file_roots_route
from backend.routes import fileviewer as fileviewer_route
from backend.routes import threads as threads_route
from backend.routes.deps import (
    get_file_roots,
    get_project_store,
    get_thread_configs,
    get_thread_imports,
    get_thread_owners,
    get_thread_secrets,
    get_user_scope,
)
from lib.content import extract_queue
from lib.content.attachment_materialize import sync_library_pdf
from lib.content.chat_store import ChatStore
from lib.content.document_service import add_extraction
from lib.content.project_store import ProjectStore
from lib.factory_client import mounted_repositories
from lib.foundation import git as git_library
from lib.foundation import git_worktree
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots, folders_shown
from lib.host_files.file_roots_repository import PostgresFileRootRepository
from lib.storage.changes import UserScope, head_cursor, latest_changes
from lib.storage.data_store import write_text
from lib.storage.storage_namespace import library_images_prefix, library_markdown
from lib.threads import engine
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.file_roots import mounted_roots
from tests.support.git import git
from tests.support.routes import request_identity, route_client
from tests.support.scope import RecordingScope
from tests.support.stores import MemoryAssetStore, MemoryDataStore
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture, thread_summary  # noqa: F401

# Replacing a PDF deletes its Nextcloud markdown copy, which must not be the developer's own
pytestmark = pytest.mark.usefixtures("documents_root")


def test_tree_lists_every_non_ignored_file_by_full_name(tmp_path):
    (tmp_path / ".gitignore").write_text("build/\n*.log\n")
    for name in ("main.py", "App.tsx", "Untitled.md", "paper.pdf", "debug.log", "build/out.js"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("")
    [root] = mounted_roots(tmp_path).tree()

    assert [child["name"] for child in root["children"]] == [".gitignore", "App.tsx", "main.py", "paper.pdf", "Untitled.md"]


def test_a_shallow_tree_lists_only_shown_folders(tmp_path):
    (tmp_path / ".gitignore").write_text("*.log\n")
    for name in ("top.md", "a/b/deep.md", "a/side/x.md", "tex/paper.tex", "docs/map/page.md", "empty/debug.log"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    roots = mounted_roots(tmp_path)

    def listed(expanded=(), whole=()):
        """Each node's path below the mount, with False for a folder that was not listed."""
        found = {}

        def visit(nodes):
            for node in nodes:
                children = node.get("children")
                found[str(Path(node["path"]).relative_to(tmp_path))] = node["type"] == "file" or children is not None
                visit(children or [])

        [root] = roots.tree((), folders_shown(expanded, whole))
        visit(root["children"])
        return found

    closed = {"a": False, "docs": False, "tex": False, ".gitignore": True, "top.md": True}
    assert listed() == closed
    assert listed([str(tmp_path / "a/b")]) == {**closed, "a": True, "a/b": True, "a/b/deep.md": True, "a/side": False}
    # One level ahead of the opened folder
    assert listed([str(tmp_path / "a")]) == {
        **closed, "a": True, "a/b": True, "a/b/deep.md": True, "a/side": True, "a/side/x.md": True,
    }
    assert listed(whole=[str(tmp_path / "docs")]) == {
        **closed, "docs": True, "docs/map": True, "docs/map/page.md": True,
    }
    assert listed(["/etc", str(tmp_path.parent)]) == closed
    [root] = roots.tree((), folders_shown([], []))
    assert [node["name"] for node in root["children"] if node.get("has_tex")] == ["tex"]


def test_a_linked_worktree_below_a_mount_is_not_listed_but_a_submodule_is(tmp_path):
    for name in ("main.py", "slot-1/main.py", "vendored/lib.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("")
    (tmp_path / "slot-1/.git").write_text("gitdir: /repo/.git/worktrees/slot-1\n")
    (tmp_path / "vendored/.git").write_text("gitdir: ../.git/modules/vendored\n")
    roots = mounted_roots(tmp_path)

    [root] = roots.tree()
    assert [child["name"] for child in root["children"]] == ["vendored", "main.py"]
    assert [file["name"] for file in roots.list_files()] == ["main.py", "lib.py"]
    [worktree] = mounted_roots(tmp_path / "slot-1").tree()
    assert [child["name"] for child in worktree["children"]] == ["main.py"]


def test_listing_follows_an_edited_gitignore(tmp_path):
    for name in ("notes.md", "debug.log"):
        (tmp_path / name).write_text("")
    (tmp_path / ".gitignore").write_text("*.log\n")
    roots = mounted_roots(tmp_path)
    assert [file["name"] for file in roots.list_files()] == [".gitignore", "notes.md"]

    (tmp_path / ".gitignore").write_text("*.md\nnotes/\n")

    assert [file["name"] for file in roots.list_files()] == [".gitignore", "debug.log"]
    [root] = roots.tree()
    assert [child["name"] for child in root["children"]] == [".gitignore", "debug.log"]


@pytest.mark.parametrize(
    ("gitignores", "files"),
    [
        pytest.param({"": "*.log\n!keep.log\n"}, ["a.log", "keep.log", "sub/keep.log"], id="negation-after-a-match"),
        pytest.param({"": "!keep.log\n*.log\n"}, ["keep.log", "note.md"], id="match-after-a-negation"),
        pytest.param({"": "*.log\n", "sub": "!*.log\n"}, ["a.log", "sub/a.log", "sub/deep/a.log"], id="deeper-file-re-includes"),
        pytest.param({"": "!*.md\n", "sub": "*.md\n"}, ["a.md", "sub/a.md"], id="deeper-file-ignores"),
        pytest.param({"": "out/\n!out/keep.md\n"}, ["out/keep.md", "a.md"], id="nothing-returns-from-an-ignored-folder"),
        pytest.param({"": "out/*\n!out/keep/\n"}, ["out/a.md", "out/keep/a.md"], id="folder-re-included"),
        pytest.param({"": "build/\n"}, ["build/a.js", "sub/build", "deep/build/a.js"], id="folder-only"),
        pytest.param({"": "/top.md\ndocs/a.md\n"}, ["top.md", "sub/top.md", "docs/a.md", "sub/docs/a.md"], id="anchored"),
        pytest.param({"sub": "/top.md\n"}, ["top.md", "sub/top.md", "sub/deep/top.md"], id="anchored-to-its-own-folder"),
        pytest.param(
            {"": "**/cache\nlogs/**\na/**/z.md\n"},
            ["cache/a", "sub/cache/a", "logs/x/a", "sub/logs/a", "a/z.md", "a/b/c/z.md", "b/z.md"],
            id="double-asterisk",
        ),
        pytest.param({"": "# comment\n\n"}, ["# comment", "a.md"], id="no-patterns"),
    ],
)
def test_a_listing_equals_gits_verdict(tmp_path, gitignores, files):
    git(tmp_path, "init", "-q")
    contents = {str(Path(folder, ".gitignore")): text for folder, text in gitignores.items()} | dict.fromkeys(files, "")
    for name, content in contents.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)

    unignored = git(tmp_path, "-c", "core.excludesFile=/dev/null", "ls-files", "--others", "--exclude-standard")

    listed = {str(Path(file["path"]).relative_to(tmp_path)) for file in mounted_roots(tmp_path).list_files()}
    assert listed == set(unignored.splitlines())


def test_the_picker_lists_a_file_under_two_nested_mounts_once(tmp_path):
    (tmp_path / ".gitignore").write_text("private.md\n")
    inner = tmp_path / "inner"
    inner.mkdir()
    for name in ("shared.md", "private.md"):
        (inner / name).write_text("")

    listed = [file["path"] for file in mounted_roots(tmp_path, inner).list_files()]

    assert listed == [str(tmp_path / ".gitignore"), str(inner / "private.md"), str(inner / "shared.md")]


def test_saving_one_changed_line_of_a_crlf_file_leaves_every_other_byte(tmp_path):
    note = tmp_path / "windows.md"
    note.write_bytes("eins\r\nzwei\r\n\r\nüber".encode())
    roots = mounted_roots(tmp_path)

    roots.write(str(note), roots.read(str(note)).replace("zwei", "two"))

    assert note.read_bytes() == "eins\r\ntwo\r\n\r\nüber".encode()


@pytest.mark.parametrize(
    ("on_disk", "saved", "expected"),
    [
        pytest.param(b"a\r\nb\r\n", "a\r\nc\r\n", b"a\r\nc\r\n", id="crlf-file-crlf-text"),
        pytest.param(b"a\nb\n", "a\nc\n", b"a\nc\n", id="lf-file-lf-text"),
        pytest.param(b"a\nb\n", "a\r\nc\r\n", b"a\r\nc\r\n", id="lf-file-crlf-text"),
        pytest.param(b"a\r\nb\n", "a\r\nc\n", b"a\r\nc\n", id="mixed-file"),
        pytest.param(None, "a\nb\n", b"a\nb\n", id="new-file-lf-text"),
        pytest.param(None, "a\r\nb\r\n", b"a\r\nb\r\n", id="new-file-crlf-text"),
    ],
)
def test_a_save_keeps_crlf_of_a_crlf_file_and_else_the_texts_own_endings(tmp_path, on_disk, saved, expected):
    note = tmp_path / "note.md"
    if on_disk is not None:
        note.write_bytes(on_disk)

    mounted_roots(tmp_path).write(str(note), saved)

    assert note.read_bytes() == expected


class _Project:
    """A project store with one project and its files in memory."""

    def __init__(self) -> None:
        self.files: list[str] = []

    def require(self, slug: str) -> None:
        """Every slug names an existing project."""

    def list_files(self, slug: str) -> list[str]:
        return list(self.files)

    def list_named_files(self, slug: str) -> list[tuple[str, str]]:
        other_projects = tuple(f for f in self.files if f.startswith("project/") and not f.startswith(f"project/{slug}/"))
        return [(f, Path(f).name) for f in self.files if f not in other_projects]

    def extraction_marks(self, slug: str) -> dict[str, str]:
        return {}

    def add_file(self, slug: str, path: str, extraction_of: str | None = None) -> list[str]:
        if path not in self.files:
            self.files.append(path)
        return self.files

    def add_files(self, slug: str, paths: list[str]) -> None:
        for path in paths:
            self.add_file(slug, path)

    def remove_file(self, slug: str, path: str) -> list[str]:
        self.files.remove(path)
        return self.files

    def replace_file(self, slug: str, old: str, new: str) -> list[str]:
        self.files = [new if f == old else f for f in self.files]
        return self.files


def _reference_client(roots: FileRoots, project: _Project, scope: RecordingScope | None = None) -> TestClient:
    """A client of the attach and document routes, which records the disk changes in *scope*."""
    return route_client(
        file_attach_route.router,
        documents_route.router,
        overrides={
            file_attach_route.get_file_roots: roots,
            file_attach_route.get_project_store: project,
            file_attach_route.get_asset_store: None,
            file_attach_route.get_extraction_publisher: None,
            file_attach_route.get_document_store: None,
            documents_route.get_architecture_store: SimpleNamespace(source_paths=lambda: []),
            documents_route.get_disk_files: DiskFiles(roots, scope or RecordingScope()),
        },
    )


def _save_client(folder: Path, scope: RecordingScope) -> TestClient:
    """A client of the file roots routes with *folder* mounted."""
    return route_client(
        file_roots_route.router,
        overrides={file_roots_route.get_file_roots: mounted_roots(folder), get_user_scope: scope},
    )


def test_a_reference_follows_its_file_moved_inside_the_mount_but_never_guesses(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    note = tmp_path / "old" / "notes.md"
    note.write_text("v1")
    client = _reference_client(mounted_roots(tmp_path), _Project())

    note.rename(tmp_path / "new" / "notes.md")
    moved = client.post("/api/fileroots/attach", params={"path": str(note)})
    (tmp_path / "old" / "notes.md").write_text("another")
    (tmp_path / "new" / "notes.md").rename(tmp_path / "notes.md")
    ambiguous = client.post("/api/fileroots/attach", params={"path": str(tmp_path / "gone" / "notes.md")})

    assert moved.json()["path"] == str((tmp_path / "new" / "notes.md").resolve())
    assert moved.json()["content"] == "v1"
    assert ambiguous.status_code == 404


def test_listing_a_project_rewrites_a_reference_whose_file_moved(tmp_path):
    (tmp_path / "docs").mkdir()
    note = tmp_path / "notes.md"
    note.write_text("v1")
    project = _Project()
    client = _reference_client(mounted_roots(tmp_path), project)
    client.post("/api/fileroots/add-to-project", json={"slug": "test", "paths": [str(note)]})

    note.rename(tmp_path / "docs" / "notes.md")
    listed = client.get("/api/documents", params={"slug": "test"})

    moved = str((tmp_path / "docs" / "notes.md").resolve())
    assert [document["path"] for document in listed.json()["documents"]] == [moved]
    assert project.files == [moved]


def test_a_changed_pdf_drops_its_stale_extraction_and_an_unchanged_one_keeps_it():
    assets = MemoryAssetStore()
    sync_library_pdf(assets, "paper.pdf", b"%PDF v1")
    assets.write("mineru_markdown", library_markdown("paper"), b"v1 text")
    assets.write("mineru_image", f"{library_images_prefix('paper')}/paper_1.png", b"img")
    assets.write("mineru_image", f"{library_images_prefix('paper-2')}/paper-2_1.png", b"other")

    sync_library_pdf(assets, "paper.pdf", b"%PDF v1")
    kept = set(assets.assets)
    sync_library_pdf(assets, "paper.pdf", b"%PDF v2")

    assert library_markdown("paper") in kept
    assert assets.assets["PDFs/paper.pdf"].content == b"%PDF v2"
    assert library_markdown("paper") not in assets.assets
    assert f"{library_images_prefix('paper')}/paper_1.png" not in assets.assets
    assert f"{library_images_prefix('paper-2')}/paper-2_1.png" in assets.assets


def test_workspace_files_join_a_project_by_reference_and_leave_it_without_touching_disk(tmp_path):
    note = tmp_path / "AGENTS.md"
    note.write_text("v1")
    project = _Project()
    scope = RecordingScope()
    client = _reference_client(mounted_roots(tmp_path), project, scope)

    added = client.post("/api/fileroots/add-to-project", json={"slug": "test", "paths": [str(note)]})

    assert added.status_code == 200
    assert project.files == [str(note.resolve())]
    assert added.json()["documents"][0]["path"] == str(note.resolve())

    removed = client.delete("/api/documents", params={"slug": "test", "path": str(note.resolve())})

    assert removed.status_code == 200
    assert removed.json() == {"removed": []}
    assert project.files == []
    assert note.read_text() == "v1"
    assert scope.changes == []


def test_a_mounted_latex_folder_joins_a_project_as_one_folder_and_leaves_it_without_touching_disk(tmp_path):
    report = tmp_path / "report"
    (report / "imgs").mkdir(parents=True)
    (report / "main.tex").write_text("\\documentclass{article}\n\\begin{document}\\end{document}\n")
    (report / "imgs" / "plot.png").write_bytes(b"\x89PNG")
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("a")
    project = _Project()
    client = _reference_client(mounted_roots(tmp_path), project)

    added = client.post("/api/fileroots/add-to-project", json={"slug": "test", "paths": [str(report), str(notes)]})

    assert project.files == [str(report.resolve()), str((notes / "a.md").resolve())]
    folder = added.json()["documents"][0]
    assert (folder["mime"], folder["name"]) == ("inode/directory", "report")
    assert {child["name"] for child in folder["children"]} == {"imgs", "main.tex"}

    removed = client.delete("/api/documents", params={"slug": "test", "path": str(report.resolve())})

    assert removed.json() == {"removed": []}
    assert project.files == [str((notes / "a.md").resolve())]
    assert (report / "imgs" / "plot.png").is_file()


def test_workspace_files_serve_raw_bytes_and_refuse_binary_as_text(tmp_path):
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\xff")
    client = route_client(
        fileviewer_route.router,
        overrides={
            fileviewer_route.get_file_roots: mounted_roots(tmp_path),
            fileviewer_route.get_document_store: None,
            fileviewer_route.get_asset_store: None,
        },
    )

    pdf = client.get("/api/fileviewer/raw", params={"path": str(tmp_path / "paper.pdf")})
    image_as_text = client.get("/api/fileviewer/text", params={"path": str(tmp_path / "image.png")})

    assert (pdf.status_code, pdf.content) == (200, b"%PDF-1.4")
    assert image_as_text.status_code == 415

    # FileResponse alone would send the bytes again
    assert pdf.headers["cache-control"] == "private, no-cache"
    raw_url = "/api/fileviewer/raw"
    reopened = client.get(raw_url, params={"path": str(tmp_path / "paper.pdf")}, headers={"If-None-Match": pdf.headers["etag"]})
    assert (reopened.status_code, reopened.content, reopened.headers["etag"]) == (304, b"", pdf.headers["etag"])
    ranged = client.get(raw_url, params={"path": str(tmp_path / "paper.pdf")}, headers={"Range": "bytes=1-3"})
    assert (ranged.status_code, ranged.content) == (206, b"PDF")


def test_diff_routes_serve_mounted_repositories_and_refuse_other_directories(tmp_path):
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    (mounted / "note.md").write_text("hi\n")
    client = route_client(file_git_route.router, overrides={file_git_route.get_file_roots: mounted_roots(mounted)})

    listing = client.get("/api/fileroots/diff/files", params={"root": str(mounted)})
    outside = client.get("/api/fileroots/diff/files", params={"root": str(tmp_path)})

    assert listing.json() == {"is_git_repository": False, "files": []}
    assert outside.status_code == 403


@pytest.mark.parametrize("host_access", [True, False])
def test_diff_routes_admit_linked_worktrees_anywhere_for_host_access_only(tmp_path, host_access):
    clone = tmp_path / "clone"
    clone.mkdir()
    git(clone, "init", "-q", "-b", "main")
    git(clone, "commit", "-q", "--allow-empty", "-m", "init")
    linked = tmp_path / "elsewhere" / "task"
    git(clone, "worktree", "add", "-q", str(linked), "-b", "task")
    (linked / "src").mkdir()
    (linked / "src" / "new.md").write_text("hi\n")
    pointing_elsewhere = tmp_path / "not-a-worktree"
    pointing_elsewhere.mkdir()
    (pointing_elsewhere / ".git").write_text("something else\n")
    roots = mounted_roots(host_access=host_access)
    client = route_client(file_git_route.router, overrides={file_git_route.get_file_roots: roots})

    def status(directory) -> int:
        return client.get("/api/fileroots/diff/files", params={"root": str(directory)}).status_code

    assert status(linked) == (200 if host_access else 403)
    assert status(linked / "src") == (200 if host_access else 403)
    assert status(clone) == 403
    assert status(tmp_path / "elsewhere") == 403
    assert status(pointing_elsewhere) == 403
    assert not roots.contains(linked / ".env")
    if host_access:
        assert roots.root_of(str(linked / "src" / "new.md")) == linked


def test_without_host_access_only_worktrees_a_mounted_clone_records_are_admitted(tmp_path, monkeypatch):
    mounted, unmounted = tmp_path / "mounted", tmp_path / "unmounted"
    for clone in (mounted, unmounted):
        clone.mkdir()
        git(clone, "init", "-q", "-b", "main")
        git(clone, "commit", "-q", "--allow-empty", "-m", "init")
    linked, removed, foreign = tmp_path / "linked", tmp_path / "removed", tmp_path / "foreign"
    git(mounted, "worktree", "add", "-q", str(linked), "-b", "linked")
    git(mounted, "worktree", "add", "-q", str(removed), "-b", "removed")
    git(mounted, "worktree", "remove", str(removed))
    git(unmounted, "worktree", "add", "-q", str(foreign), "-b", "foreign")
    (linked / "src").mkdir()
    removed.mkdir()
    claiming = tmp_path / "claiming"
    claiming.mkdir()
    # Both claim a record of the mounted clone: one that names another folder, and one that is gone
    (claiming / ".git").write_text((linked / ".git").read_text())
    (removed / ".git").write_text(f"gitdir: {mounted}/.git/worktrees/removed\n")
    roots = mounted_roots(mounted)
    listed = []
    list_paths = git_worktree.linked_worktree_paths
    monkeypatch.setattr(git_worktree, "linked_worktree_paths", lambda root: listed.append(root) or list_paths(root))

    assert roots.root_of(str(linked)) == linked
    assert roots.root_of(str(linked / "src")) == linked
    assert listed == []  # a confirmed worktree needs no other record
    for refused in (claiming, foreign, removed):
        assert not roots.contains(refused), refused


@pytest.mark.parametrize("host_access", [False, True])
def test_host_access_reaches_unmounted_files_but_never_credentials(tmp_path, monkeypatch, host_access):
    home, outside = tmp_path / "home", tmp_path / "outside"
    mounted, elsewhere = home / "mounted", home / "elsewhere"
    monkeypatch.setenv("HOME", str(home))
    for directory in (mounted, elsewhere / ".secrets", elsewhere / ".ssh", elsewhere / ".config" / "gh", outside):
        directory.mkdir(parents=True)
    secret_names = (".env", ".secrets/notes.txt", ".ssh/id_ed25519", ".netrc", ".config/gh/hosts.yml")
    secrets = [elsewhere / name for name in secret_names]
    for path in (mounted / ".env", elsewhere / "notes.md", outside / "notes.md", *secrets):
        path.write_text("v1")
    client = route_client(
        fileviewer_route.router,
        file_roots_route.router,
        overrides={
            fileviewer_route.get_file_roots: mounted_roots(mounted, host_access=host_access),
            fileviewer_route.get_document_store: None,
            get_user_scope: RecordingScope(),
        },
    )

    def read_status(path) -> int:
        return client.get("/api/fileviewer/text", params={"path": str(path)}).status_code

    saved = client.post("/api/fileroots/file", json={"path": str(elsewhere / "notes.md"), "content": "v2"})

    assert read_status(mounted / ".env") == 200
    assert read_status(elsewhere / "notes.md") == (200 if host_access else 403)
    assert (saved.status_code < 400) == host_access
    assert (elsewhere / "notes.md").read_text() == ("v2" if host_access else "v1")
    assert read_status(outside / "notes.md") == (200 if host_access else 403)
    for secret in secrets:
        assert read_status(secret) == 403, secret


@pytest.mark.parametrize("secret", [
    ".config/gigachad/secrets.env",
    ".config/gigachad-bot/env",
    ".config/gigachad-bot/env.bak-20261020",
    ".local/state/gigachad-bot/genai-host.token",
    ".local/state/gigachad-bot/pi-gateway.token",
    ".local/state/gigachad-bot/tool-server.json",
    ".local/state/gigachad-bot/factory-grants.json",
    ".local/state/gigachad-bot/prod-tools/tool-server.json",
    ".pi/agent/web-search.json",
    ".bws-token",
    ".claude/.credentials.json",
    ".claude.json",
    ".codex/auth.json",
    ".config/gigachad/desktop-updater.key",
])
def test_secret_files_are_never_served(tmp_path, monkeypatch, secret):
    monkeypatch.setenv("HOME", str(tmp_path))
    file, neighbour = tmp_path / secret, (tmp_path / secret).with_name("notes.md")
    file.parent.mkdir(parents=True, exist_ok=True)
    for path in (file, neighbour):
        path.write_text("v1")
    client = route_client(
        fileviewer_route.router,
        file_roots_route.router,
        overrides={
            fileviewer_route.get_file_roots: mounted_roots(host_access=True),
            fileviewer_route.get_document_store: None,
            get_user_scope: RecordingScope(),
        },
    )

    def read_status(path: Path) -> int:
        return client.get("/api/fileviewer/text", params={"path": str(path)}).status_code

    saved = client.post("/api/fileroots/file", json={"path": str(file), "content": "v2"})

    assert read_status(neighbour) == 200
    assert read_status(file) == 403
    assert saved.status_code == 400
    assert file.read_text() == "v1"


def test_renaming_moves_no_secret_file_into_reach_but_a_mounted_file_or_link(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    mounted, unmounted, outside = tmp_path / "mounted", tmp_path / "home" / "app", tmp_path / "outside.md"
    for folder in (mounted, unmounted):
        folder.mkdir(parents=True)
        (folder / ".env").write_text("secret")
    outside.write_text("elsewhere")
    (mounted / "link.md").symlink_to(outside)
    roots = mounted_roots(mounted, host_access=True)

    with pytest.raises(ValueError):
        roots.rename(str(unmounted / ".env"), "notes.md")
    roots.rename(str(mounted / ".env"), "env.md")
    roots.rename(str(mounted / "link.md"), "moved.md")

    assert [path.name for path in unmounted.iterdir()] == [".env"]
    assert sorted(path.name for path in mounted.iterdir()) == ["env.md", "moved.md"]
    assert (mounted / "moved.md").is_symlink()
    assert outside.exists()


@pytest.fixture
def roots_of(postgres_pool, clean_database) -> Callable[[UUID], FileRoots]:
    """Loads the file roots of a user from the test database."""
    return lambda user_id: FileRoots(repository=PostgresFileRootRepository(UserScope(postgres_pool, user_id)))


def test_a_mount_is_reached_and_removed_by_its_own_user_only(tmp_path, postgres_pool, roots_of):
    note = tmp_path / "notes.md"
    note.write_text("private")

    alice, bob = create_user(postgres_pool), create_user(postgres_pool)
    roots_of(alice).add_root(str(tmp_path))

    assert roots_of(alice).read(str(note)) == "private"
    assert roots_of(bob).roots() == []
    with pytest.raises(ValueError):
        roots_of(bob).read(str(note))
    roots_of(bob).remove_root(str(tmp_path))
    assert roots_of(alice).roots() == [str(tmp_path)]


def test_overlapping_requests_change_only_the_folders_they_name(tmp_path, postgres_pool, roots_of):
    folders = [tmp_path / name for name in ("old-a", "old-b", "new-a", "new-b")]
    for folder in folders:
        folder.mkdir()
    old_a, old_b, new_a, new_b = map(str, folders)
    user = create_user(postgres_pool)
    for folder in (old_a, old_b):
        roots_of(user).add_root(folder)
    before = head_cursor(postgres_pool, user)

    first, second = roots_of(user), roots_of(user)
    first.add_root(new_a)
    first.remove_root(old_a)
    second.add_root(new_b)
    second.remove_root(old_b)

    assert roots_of(user).roots() == [new_a, new_b]
    changes = latest_changes(postgres_pool, user, before)
    assert [(change["operation"], change["resource_key"]) for change in changes] == [
        ("write", new_a), ("delete", old_a), ("write", new_b), ("delete", old_b),
    ]


def test_a_mount_is_removed_whatever_spelling_it_was_registered_in(tmp_path, postgres_pool, roots_of):
    folder, link = tmp_path / "notes", tmp_path / "link"
    folder.mkdir()
    link.symlink_to(folder)
    user = create_user(postgres_pool)
    PostgresFileRootRepository(UserScope(postgres_pool, user)).add(str(link))
    assert roots_of(user).roots() == [str(folder)]

    roots_of(user).remove_root(str(folder))

    assert roots_of(user).roots() == []


def test_an_unmounted_repository_is_mounted_again_by_hand_only(tmp_path, monkeypatch, postgres_pool, roots_of):
    monkeypatch.setenv("HOME", str(tmp_path))
    clone = tmp_path / "clone"
    clone.mkdir()
    git(clone, "init", "-q")
    user = create_user(postgres_pool)
    assert roots_of(user).mount_repositories_of([str(clone)]) == [clone]
    loaded_before_the_removal = roots_of(user)

    roots_of(user).remove_root(str(clone))
    assert roots_of(user).mount_repositories_of([str(clone)]) == []
    assert roots_of(user).roots() == []

    loaded_before_the_removal.add_root(str(clone))
    assert roots_of(user).roots() == [str(clone)]

    with postgres_pool.connection() as connection:
        assert connection.execute("SELECT path FROM removed_mounts").fetchall() == []


def test_mounting_by_hand_gives_a_git_repository_a_project_and_another_folder_none(tmp_path, monkeypatch):
    # Keeps the factory out of the registration that follows a mount
    monkeypatch.setattr(mounted_repositories, "is_preview", lambda: True)
    repository, folder = tmp_path / "repository", tmp_path / "folder"
    repository.mkdir()
    folder.mkdir()
    git(repository, "init", "-q")
    projects = ProjectStore(ChatStore(data_store=MemoryDataStore()), rename=lambda *_: None)
    overrides = {get_file_roots: mounted_roots(), get_project_store: projects, get_request_identity: request_identity()}
    client = route_client(file_roots_route.router, overrides=overrides)

    for path in (repository, folder):
        assert client.post("/api/fileroots/roots", json={"path": str(path)}).status_code == 204

    assert [project["linked_root"] for project in projects.list_projects()] == [str(repository)]


def test_writing_a_file_records_a_document_change_keyed_by_its_resolved_path(tmp_path):
    (tmp_path / "docs").mkdir()
    note = tmp_path / "docs" / "notes.md"
    note.write_text("v1")
    scope = RecordingScope()
    client = _save_client(tmp_path, scope)

    saved = client.post("/api/fileroots/file", json={"path": str(tmp_path / "docs" / ".." / "docs" / "notes.md"), "content": "v2"})
    refused = client.post("/api/fileroots/file", json={"path": str(tmp_path.parent / "outside.md"), "content": "x"})

    assert saved.status_code == 200
    assert refused.status_code == 400
    assert note.read_text() == "v2"
    assert scope.changes == [{"kind": "document", "key": str(note.resolve()), "operation": "write"}]


@pytest.mark.parametrize(
    ("body", "status", "answered", "stored"),
    [
        pytest.param({"content": "ONE\n2\n3\n", "base": "1\n2\n3\n"}, 200, "ONE\n2\nTHREE\n", "ONE\n2\nTHREE\n", id="separate"),
        pytest.param({"content": "1\n2\nmine\n", "base": "1\n2\n3\n"}, 409, None, "1\n2\nTHREE\n", id="same-line"),
        pytest.param({"content": "1\n2\nmine\n", "base": "1\n2\nTHREE\n"}, 200, None, "1\n2\nmine\n", id="base-is-current"),
        pytest.param({"content": "ONE\n2\n3\n"}, 200, None, "ONE\n2\n3\n", id="no-base-overwrites"),
    ],
)
def test_a_save_over_a_file_changed_on_disk(tmp_path, body, status, answered, stored):
    note = tmp_path / "notes.md"
    note.write_text("1\n2\nTHREE\n")
    scope = RecordingScope()
    client = _save_client(tmp_path, scope)

    saved = client.post("/api/fileroots/file", json={"path": str(note), **body})

    assert saved.status_code == status
    assert saved.json().get("content") == answered
    assert note.read_text() == stored
    assert len(scope.changes) == (1 if status == 200 else 0)


@pytest.mark.parametrize(
    ("base", "answered", "stored"),
    [
        pytest.param("1\n2\n3\n", "ONE\n2\nTHREE\n", b"ONE\r\n2\r\nTHREE\r\n", id="merged"),
        pytest.param("1\n2\nTHREE\n", None, b"ONE\r\n2\r\n3\r\n", id="line-endings-are-no-change"),
    ],
)
def test_a_save_over_a_crlf_file_compares_lf_text_and_keeps_crlf(tmp_path, base, answered, stored):
    note = tmp_path / "windows.md"
    note.write_bytes(b"1\r\n2\r\nTHREE\r\n")
    client = _save_client(tmp_path, RecordingScope())

    saved = client.post("/api/fileroots/file", json={"path": str(note), "content": "ONE\n2\n3\n", "base": base})

    assert saved.json()["content"] == answered
    assert note.read_bytes() == stored


def test_a_save_over_a_file_that_is_gone_writes_it_anew_only_from_an_empty_base(tmp_path):
    note = tmp_path / "notes.md"
    scope = RecordingScope()
    client = _save_client(tmp_path, scope)

    refused = client.post("/api/fileroots/file", json={"path": str(note), "content": "mine", "base": "old"})

    assert (refused.status_code, refused.json()["detail"]["code"]) == (409, "file_gone")
    assert not note.exists()
    assert scope.changes == []

    saved = client.post("/api/fileroots/file", json={"path": str(note), "content": "mine", "base": ""})

    assert saved.status_code == 200
    assert note.read_text() == "mine"


def test_renaming_a_file_stays_in_its_folder_inside_the_roots(tmp_path):
    mounted = tmp_path / "mounted"
    (mounted / "docs").mkdir(parents=True)
    (mounted / "docs" / "notes.md").write_text("v1")
    (mounted / "docs" / "taken.md").write_text("other")
    roots = mounted_roots(mounted)

    assert roots.rename(str(mounted / "docs" / "notes.md"), "ideas.md") == (mounted / "docs" / "ideas.md").resolve()

    assert (mounted / "docs" / "ideas.md").read_text() == "v1" and not (mounted / "docs" / "notes.md").exists()
    with pytest.raises(FileExistsError):
        roots.rename(str(mounted / "docs" / "ideas.md"), "taken.md")
    with pytest.raises(FileNotFoundError):
        roots.rename(str(mounted / "docs" / "notes.md"), "gone.md")
    for name in ("", "../escape.md", "sub/x.md"):
        with pytest.raises(ValueError, match="Invalid file name"):
            roots.rename(str(mounted / "docs" / "ideas.md"), name)
    assert (mounted / "docs" / "ideas.md").is_file() and (mounted / "docs" / "taken.md").read_text() == "other"


def test_unreadable_file_is_refused_not_a_server_error(tmp_path):
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    locked = mounted / "locked.md"
    locked.write_text("x")
    locked.chmod(0)
    client = route_client(
        fileviewer_route.router,
        overrides={fileviewer_route.get_file_roots: mounted_roots(mounted), fileviewer_route.get_document_store: None},
    )
    try:
        response = client.get("/api/fileviewer/text", params={"path": str(locked)})
    finally:
        locked.chmod(0o600)
    assert (response.status_code, response.json()["detail"]) == (403, "Unknown file path")


def test_extraction_markdown_joins_the_project_files_and_keeps_an_edited_copy():
    docs = MemoryDataStore()
    projects = ProjectStore(ChatStore(data_store=docs), rename=lambda *_: None)
    projects.create_project("Thesis")
    key = "project/thesis/document/paper.md"

    add_extraction(projects, docs, "thesis", "paper", "# v1")
    write_text(docs, key, "# my edit")
    add_extraction(projects, docs, "thesis", "paper", "# v2")

    assert projects.list_files("thesis") == [key]
    assert docs.read_bytes(key)[0] == b"# my edit"


def make_files(base, names):
    for name in names:
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_text("")


def test_listings_hide_latex_build_output_but_keep_unrelated_aux_files(tmp_path):
    make_files(tmp_path, [
        "paper/main.tex", "paper/refs.bib", "paper/main.aux", "paper/main.log", "paper/main.synctex.gz", "paper/main.view.pdf",
        "paper/.latex-build/main.pdf", "paper/lonely.aux", "paper/imgs/plot.png",
    ])
    roots = mounted_roots(tmp_path)
    [root] = roots.tree()
    [paper] = root["children"]

    shown = ["imgs", "lonely.aux", "main.tex", "refs.bib"]
    assert [child["name"] for child in paper["children"]] == shown
    assert sorted(file["name"] for file in roots.list_files()) == sorted([*shown[1:], "plot.png"])


def test_host_access_admits_a_home_file_without_listing_the_clones_worktrees(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    clones = [tmp_path / f"clone{index}" for index in range(3)]
    for clone in clones:
        clone.mkdir()
        git(clone, "init", "-q")
    listed = []
    monkeypatch.setattr(git_worktree, "linked_worktree_paths", lambda root: listed.append(root) or [])
    (tmp_path / "notes.md").write_text("hi")

    assert mounted_roots(*clones, host_access=True).contains(tmp_path / "notes.md")
    assert listed == []


def test_listing_threads_mounts_each_thread_repository_once_with_its_project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    repository, user_mount, plain = tmp_path / "git" / "repo_map", tmp_path / "notes", tmp_path / "plain"
    for directory in (repository / "src", user_mount, plain):
        directory.mkdir(parents=True)
    git(repository, "init", "-q", "-b", "main")
    git(repository, "commit", "-q", "--allow-empty", "-m", "init")
    worktree = tmp_path / "git" / "worktrees" / "repo_map" / "task"
    git(repository, "worktree", "add", "-q", str(worktree), "-b", "task")
    saved = [str(user_mount)]
    repository_stub = SimpleNamespace(load=lambda: list(saved), add_unless_removed=lambda paths: saved.extend(paths) or paths)
    roots = FileRoots(repository=repository_stub)
    projects = ProjectStore(ChatStore(data_store=MemoryDataStore()), rename=lambda *_: None)
    folders = {"in-src": repository / "src", "in-root": repository, "in-worktree": worktree, "plain": plain}

    async def list_threads(thread_ids):
        return [thread_summary(thread_id, cwd=str(folders[thread_id])) for thread_id in thread_ids]

    monkeypatch.setattr(engine, "list_threads", list_threads)
    client = route_client(threads_route.router, overrides={
        get_request_identity: request_identity(),
        get_thread_owners: SimpleNamespace(listed=lambda: list(folders), read_times=lambda thread_ids: {}),
        get_thread_imports: SimpleNamespace(by_threads=lambda thread_ids: {}, of_originals=lambda session_ids: []),
        get_thread_secrets: SimpleNamespace(threads_with_open_requests=lambda thread_ids: set()),
        get_thread_configs: SimpleNamespace(identities_of=lambda thread_ids: {}),
        get_file_roots: roots,
        get_project_store: projects,
    })

    for _ in range(2):
        assert client.get("/api/threads", params={"cwd": str(plain)}).status_code == 200

    assert saved == [str(user_mount), str(repository)]
    assert [(project["name"], project["linked_root"]) for project in projects.list_projects()] == [("repo_map", str(repository))]


def test_worktree_listing_reads_the_status_only_of_the_worktrees_the_sidebar_shows(tmp_path):
    clone = tmp_path / "clone"
    git(tmp_path, "init", "-q", "-b", "main", str(clone))
    git(clone, "commit", "-q", "--allow-empty", "-m", "init")
    git(clone, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/trunk")
    worktrees = {branch: tmp_path / branch for branch in ("trunk", "mounted", "selected", "hidden")}
    for branch, path in worktrees.items():
        git(clone, "worktree", "add", "-q", "-b", branch, str(path))
    roots = mounted_roots(clone, worktrees["mounted"])
    client = route_client(file_git_route.router, overrides={file_git_route.get_file_roots: roots})

    params = {"root": str(clone), "checkout": str(worktrees["selected"])}
    listing = client.get("/api/fileroots/worktrees", params=params).json()

    listed = {entry["branch"]: entry for entry in listing["worktrees"]}
    assert {branch: entry["changed_files"] for branch, entry in listed.items()} == {
        "main": 0, "trunk": 0, "mounted": 0, "selected": 0, "hidden": None,
    }
    assert listed["hidden"] == {
        "path": str(worktrees["hidden"]), "branch": "hidden", "is_main": False, "changed_files": None, "ahead": None, "behind": None,
    }


@pytest.fixture
def git_folders(tmp_path, monkeypatch) -> list[Path]:
    """The folders git was started in, with *tmp_path* as the home directory."""
    # Only repositories in the home directory are mounted
    monkeypatch.setenv("HOME", str(tmp_path))
    started: list[Path] = []
    run_git = git_library.run_git

    def recorded_run_git(folder: Path, *args: str, **options: object):
        started.append(folder)
        return run_git(folder, *args, **options)

    monkeypatch.setattr(git_library, "run_git", recorded_run_git)
    return started


def _clone_with_worktree(clone: Path, worktree: Path) -> None:
    clone.mkdir(parents=True)
    git(clone, "init", "-q", "-b", "main")
    git(clone, "commit", "-q", "--allow-empty", "-m", "init")
    git(clone, "worktree", "add", "-q", str(worktree), "-b", "task")


def test_a_second_mount_round_starts_no_git_and_mounts_an_unmounted_repository_again(tmp_path, git_folders):
    clone, worktree, plain = tmp_path / "clone", tmp_path / "worktree", tmp_path / "plain"
    _clone_with_worktree(clone, worktree)
    (clone / "src").mkdir()
    plain.mkdir()
    folders = [str(folder) for folder in (clone, clone / "src", worktree, plain)]
    assert mounted_roots().mount_repositories_of(folders) == [clone]
    assert git_folders

    git_folders.clear()

    assert mounted_roots(clone).mount_repositories_of(folders) == []
    assert mounted_roots().mount_repositories_of(folders) == [clone]
    assert git_folders == []


def _becomes_a_repository(home: Path) -> None:
    git(home / "plain", "init", "-q")


def _becomes_a_repository_of_its_own(home: Path) -> None:
    git(home / "clone" / "src", "init", "-q")


def _is_removed(home: Path) -> None:
    shutil.rmtree(home / "clone" / "src")


def _stops_being_a_repository(home: Path) -> None:
    shutil.rmtree(home / "clone" / ".git")


def _worktree_goes_to_another_clone(home: Path) -> None:
    shutil.rmtree(home / "worktree")
    _clone_with_worktree(home / "other", home / "worktree")


def _clone_of_the_worktree_moves(home: Path) -> None:
    (home / "clone").rename(home / "moved")


@pytest.mark.parametrize(("folder", "change", "mounted_before", "mounted_after"), [
    ("plain", _becomes_a_repository, [], ["plain"]),
    ("clone/src", _becomes_a_repository_of_its_own, ["clone"], ["clone/src"]),
    ("clone/src", _is_removed, ["clone"], []),
    ("clone", _stops_being_a_repository, ["clone"], []),
    ("worktree", _worktree_goes_to_another_clone, ["clone"], ["other"]),
    ("worktree", _clone_of_the_worktree_moves, ["clone"], []),
])
def test_a_folder_changed_between_mount_rounds_is_mounted_as_it_is_now(
    tmp_path, monkeypatch, folder, change, mounted_before, mounted_after,
):
    monkeypatch.setenv("HOME", str(tmp_path))
    _clone_with_worktree(tmp_path / "clone", tmp_path / "worktree")
    (tmp_path / "clone" / "src").mkdir()
    (tmp_path / "plain").mkdir()
    folders = [str(tmp_path / folder)]
    assert mounted_roots().mount_repositories_of(folders) == [tmp_path / name for name in mounted_before]

    change(tmp_path)

    assert mounted_roots().mount_repositories_of(folders) == [tmp_path / name for name in mounted_after]


def test_attaching_a_project_pdf_never_answers_the_text_of_its_namesake_in_another_project(monkeypatch):
    monkeypatch.setattr(extract_queue, "enqueue", lambda _pdf: None)
    assets = MemoryAssetStore()
    client = route_client(
        file_attach_route.router,
        documents_route.router,
        overrides={
            file_attach_route.get_file_roots: None,
            file_attach_route.get_project_store: _Project(),
            file_attach_route.get_document_store: MemoryDataStore(),
            file_attach_route.get_asset_store: assets,
            file_attach_route.get_extraction_publisher: lambda *_: None,
        },
    )
    for slug in ("first", "second"):
        upload = {"file": ("slides.pdf", f"%PDF {slug}".encode(), "application/pdf")}
        assert client.post("/api/documents/write-binary", params={"slug": slug}, files=upload).status_code == 200
        assets.write("mineru_markdown", library_markdown("slides"), f"text of {slug}".encode())

    first_key = "project/first/document/slides.pdf"
    attached = client.post("/api/fileroots/attach", params={"path": first_key}).json()

    assert (attached["path"], attached["parsedMd"], attached["extractionFailed"]) == (first_key, None, False)
    assert assets.assets["PDFs/slides.pdf"].content == b"%PDF first"


def test_an_interrupted_pdf_replacement_leaves_no_old_text(monkeypatch):
    assets = MemoryAssetStore()
    sync_library_pdf(assets, "paper.pdf", b"%PDF v1")
    assets.write("mineru_markdown", library_markdown("paper"), b"text of v1")

    def interrupted(*_args: object) -> None:
        raise ConnectionError

    monkeypatch.setattr("lib.content.attachment_materialize.store_library_pdf", interrupted)
    with pytest.raises(ConnectionError):
        sync_library_pdf(assets, "paper.pdf", b"%PDF v2")

    assert library_markdown("paper") not in assets.assets


def test_host_access_opens_files_anywhere_but_in_system_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    report = tmp_path / "report.md"
    report.write_text("v1")
    roots = mounted_roots(host_access=True)

    assert roots.resolve(str(report)) == report
    assert not mounted_roots().contains(report)
    with pytest.raises(FileNotFoundError):
        roots.resolve(str(tmp_path / "gone.md"))
    assert roots.contains(Path("/etc/hostname"))
    assert roots.contains(Path("/run/media/disk/notes.md"))
    for system_file in ("/proc/self/environ", "/dev/zero", "/sys/kernel/notes", "/run/secrets/key"):
        assert not roots.contains(Path(system_file)), system_file
