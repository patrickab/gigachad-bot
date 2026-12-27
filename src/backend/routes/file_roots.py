"""File-root routes: mounts, their trees, host browsing, and reading and writing mounted files. The API owns every filesystem access.

The UI never touches a file root directly: it lists files (`/files`), previews one
(`/rendered`) and writes one (`/file`). Attaching lives in `file_attach`, git diffs
and worktrees in `file_git`, all under the same `/api/fileroots` prefix.

Handlers are plain `def`: they walk directories and read files synchronously,
so FastAPI runs them in its threadpool instead of blocking the event loop.
"""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from backend.routes.deps import get_disk_files, get_file_roots
from backend.routes.schemas import FileContent, OkResponse, RootFile, RootFileWrite, RootFileWritten
from lib.factory_client import mounted_repositories
from lib.foundation import git_worktree
from lib.foundation.git import GitError
from lib.foundation.text_merge import TextMergeConflict, TextMergeError
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots, folders_shown
from lib.host_files.file_search import prepare_search, search_files
from lib.host_files.host_access import list_directories
from lib.threads import repository_index

router = APIRouter(prefix="/api/fileroots", tags=["fileroots"])


class RootsEnabledResponse(BaseModel):
    enabled: bool


class RootFileListResponse(RootsEnabledResponse):
    files: list[RootFile]


class FileTreeNode(BaseModel):
    name: str
    path: str
    type: str
    mount: str | None = None
    project: str | None = None
    # A folder without `children` was not listed; `has_tex` then tells whether a `.tex` file lies directly in it.
    has_tex: bool | None = None
    children: list["FileTreeNode"] | None = None


class FileTreeResponse(BaseModel):
    enabled: bool
    tree: list[FileTreeNode]


class RootListResponse(BaseModel):
    roots: list[str]


class RootBody(BaseModel):
    path: str


class CloneBody(BaseModel):
    url: str


class DirectoryListing(BaseModel):
    path: str
    parent: str | None
    directories: list[str]


@router.get("/files", response_model=RootFileListResponse)
def list_files(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootFileListResponse:
    return RootFileListResponse(enabled=roots.enabled, files=roots.list_files())


@router.get("/search", response_model=RootFileListResponse)
def search(
    query: str,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    folder: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> RootFileListResponse:
    """The files that match *query* best, only those in *folder* when given. A blank query only prepares the next search."""
    needle = query.strip()
    if not needle:
        prepare_search(roots)
        return RootFileListResponse(enabled=roots.enabled, files=[])
    return RootFileListResponse(enabled=roots.enabled, files=search_files(roots, needle, folder, limit))


@router.get("/enabled", response_model=RootsEnabledResponse)
def roots_enabled(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootsEnabledResponse:
    """Whether any root is mounted, without walking it: the file list loads when the picker opens."""
    return RootsEnabledResponse(enabled=roots.enabled)


@router.get("/roots", response_model=RootListResponse)
def list_roots(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootListResponse:
    """The mounts that exist as folders, in their registered order, without walking them."""
    return RootListResponse(roots=[root for root in roots.roots() if Path(root).is_dir()])


@router.get("/tree", response_model=FileTreeResponse, response_model_exclude_none=True)
def list_tree(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    worktree: Annotated[list[str] | None, Query()] = None,
    *,
    shallow: bool = False,
    expanded: Annotated[list[str] | None, Query()] = None,
    whole: Annotated[list[str] | None, Query()] = None,
) -> FileTreeResponse:
    """Every root's tree, a root shows one of its *worktree* paths instead of its own files when listed.

    *shallow* lists the roots' own entries, those of the *expanded* folders and of the folders in them, and everything
    in the *whole* ones. Without it every folder is listed, tens of megabytes for a large mount: older desktop apps
    still ask that way.
    """
    is_open = folders_shown(expanded or [], whole or []) if shallow else None
    return FileTreeResponse(enabled=roots.enabled, tree=roots.tree(worktree or [], is_open))


# Mounting, cloning and browsing act on the machine owner's host: a mounted root is readable in full.
_MOUNTING = host_access_only("mounting host folders")


@router.post("/roots", response_model=OkResponse, dependencies=[_MOUNTING])
def add_root(
    body: RootBody, roots: Annotated[FileRoots, Depends(get_file_roots)], after_answer: BackgroundTasks
) -> dict[str, bool]:
    with http_errors((ValueError, 400, None)):
        folder = roots.add_root(body.path)
    repository_index.add(folder)  # a mounted folder holds Pi sessions
    after_answer.add_task(mounted_repositories.register, [str(folder)])
    return {"ok": True}


@router.post("/clone", response_model=OkResponse, dependencies=[_MOUNTING])
def clone_root(
    body: CloneBody, roots: Annotated[FileRoots, Depends(get_file_roots)], after_answer: BackgroundTasks
) -> dict[str, bool]:
    """Clone an https or ssh repository link into `~/git/<repository>`, mount it and offer it to Pi sessions."""
    with http_errors((GitError, 400, None)):
        folder = git_worktree.clone_repository(body.url)
    roots.add_root(str(folder))
    repository_index.add(folder)
    after_answer.add_task(mounted_repositories.register, [str(folder)])
    return {"ok": True}


@router.delete("/roots", response_model=OkResponse)
def remove_root(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> dict[str, bool]:
    roots.remove_root(path)
    return {"ok": True}


@router.get("/browse", response_model=DirectoryListing, dependencies=[_MOUNTING])
def browse_directories(path: Annotated[str, Query()] = "~") -> DirectoryListing:
    """List the subdirectories of *path* on the backend host, to pick a new root."""
    with http_errors((NotADirectoryError, 404, f"Not a directory: {path}"), (PermissionError, 403, f"Cannot read {path}")):
        directory, names = list_directories(path)
    parent = str(directory.parent) if directory.parent != directory else None
    return DirectoryListing(path=str(directory), parent=parent, directories=names)


_CHANGED_ON_DISK = "The file changed on disk and cannot be merged, so your text was not saved. Save again to replace the file with it."


@router.post("/file", response_model=RootFileWritten)
def write_file(body: RootFileWrite, files: Annotated[DiskFiles, Depends(get_disk_files)]) -> RootFileWritten:
    """Write a file-root file and record the change for the user's other devices.

    With a `base` the changes the file got since are merged in, 409 and nothing written when they cannot be.
    """
    with http_errors(
        (TextMergeConflict, 409, _CHANGED_ON_DISK),
        (TextMergeError, 500, None),
        ((OSError, ValueError), 400, None),
    ):
        if body.base is None:
            files.write(body.path, body.content)
            return RootFileWritten(ok=True)
        stored = files.write_over(body.path, body.content, body.base)
    return RootFileWritten(ok=True, content=None if stored == body.content else stored)


@router.get("/rendered", response_model=FileContent)
def read_rendered(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileContent:
    with http_errors(((FileNotFoundError, ValueError), 404, None)):
        raw = roots.read(path)
        return FileContent(path=path, content=roots.resolve_wiki_content(raw, path))
