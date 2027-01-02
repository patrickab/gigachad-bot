"""Routes of the mounted folders: mount, clone, browse the host, list, search, read and write files.

A mounted or cloned main checkout of a git repository gets a project, any other folder none.
"""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from backend.routes.deps import get_disk_files, get_file_roots, get_project_store
from backend.routes.schemas import FileContent, RootFile, RootFileWrite, RootFileWritten
from lib.content.project_store import ProjectStore
from lib.factory_client import mounted_repositories
from lib.foundation import git_worktree
from lib.foundation.git import GitError, remembered_main_checkout
from lib.foundation.text_merge import TextMergeConflict, TextMergeError
from lib.host_files.disk_files import DiskFiles, FileGoneError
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
    # Only on a folder without `children`, which was not listed: whether a `.tex` file lies directly in it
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
    """The files that match *query* best, in *folder* when given. A blank query finds nothing but speeds up the next one."""
    needle = query.strip()
    if not needle:
        prepare_search(roots)
        return RootFileListResponse(enabled=roots.enabled, files=[])
    return RootFileListResponse(enabled=roots.enabled, files=search_files(roots, needle, folder, limit))


@router.get("/enabled", response_model=RootsEnabledResponse)
def roots_enabled(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootsEnabledResponse:
    """Whether any mounted folder exists."""
    return RootsEnabledResponse(enabled=roots.enabled)


@router.get("/roots", response_model=RootListResponse)
def list_roots(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootListResponse:
    """The mounted folders that exist, oldest first."""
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
    """The files and folders of every root. A root with a checkout in *worktree* shows that checkout instead.

    With *shallow* only the roots, the *expanded* folders, the folders directly in them and everything in the *whole*
    ones are listed.
    """
    # Older desktop apps do not send `shallow` and expect every folder
    is_open = folders_shown(expanded or [], whole or []) if shallow else None
    return FileTreeResponse(enabled=roots.enabled, tree=roots.tree(worktree or [], is_open))


# A mounted folder is readable in full, so only logins with host access choose one
_MOUNTING = host_access_only("mounting host folders")


def set_up_mounts(folders: list[Path], projects: ProjectStore, after_answer: BackgroundTasks) -> None:
    """Offer newly mounted *folders* to agents and the factory, each main checkout of a git repository with a project."""
    for folder in folders:
        repository_index.add(folder)
        if remembered_main_checkout(folder) == folder:
            projects.ensure_folder_project(str(folder))
    after_answer.add_task(mounted_repositories.register, [str(folder) for folder in folders])


@router.post("/roots", status_code=204, dependencies=[_MOUNTING])
def add_root(
    body: RootBody,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    after_answer: BackgroundTasks,
) -> None:
    with http_errors((ValueError, 400, None)):
        folder = roots.add_root(body.path)
    set_up_mounts([folder], projects, after_answer)


@router.post("/clone", status_code=204, dependencies=[_MOUNTING])
def clone_root(
    body: CloneBody,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    after_answer: BackgroundTasks,
) -> None:
    """Clone an https or ssh link into `~/git/<repository>` and mount it."""
    with http_errors((GitError, 400, None)):
        folder = git_worktree.clone_repository(body.url)
    set_up_mounts([roots.add_root(str(folder))], projects, after_answer)


@router.delete("/roots", status_code=204)
def remove_root(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> None:
    roots.remove_root(path)


@router.get("/browse", response_model=DirectoryListing, dependencies=[_MOUNTING])
def browse_directories(path: Annotated[str, Query()] = "~") -> DirectoryListing:
    """The subdirectories of *path* anywhere on the backend's host."""
    with http_errors((NotADirectoryError, 404, f"Not a directory: {path}"), (PermissionError, 403, f"Cannot read {path}")):
        directory, names = list_directories(path)
    parent = str(directory.parent) if directory.parent != directory else None
    return DirectoryListing(path=str(directory), parent=parent, directories=names)


_CHANGED_ON_DISK = "The file changed on disk and cannot be merged, so your text was not saved. Save again to replace the file with it."
# The frontend tells this 409 from the one above by its code (`isFileGone`)
_FILE_GONE = {"code": "file_gone", "message": "The file was deleted or moved on disk, so nothing was saved."}


@router.post("/file", response_model=RootFileWritten)
def write_file(body: RootFileWrite, files: Annotated[DiskFiles, Depends(get_disk_files)]) -> RootFileWritten:
    """Write a file. With a `base` the changes the file got since are merged in, or 409 and nothing written.

    A file that is gone is written only without a `base` or with an empty one.
    """
    with http_errors(
        (TextMergeConflict, 409, _CHANGED_ON_DISK),
        (FileGoneError, 409, _FILE_GONE),
        (TextMergeError, 500, None),
        ((OSError, ValueError), 400, None),
    ):
        if body.base is None:
            files.write(body.path, body.content)
            return RootFileWritten()
        stored = files.write_over(body.path, body.content, body.base)
    return RootFileWritten(content=None if stored == body.content else stored)


@router.get("/rendered", response_model=FileContent)
def read_rendered(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileContent:
    with http_errors(((FileNotFoundError, ValueError), 404, None)):
        raw = roots.read(path)
        return FileContent(path=path, content=roots.resolve_wiki_content(raw, path))
