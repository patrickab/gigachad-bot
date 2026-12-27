"""`/api/pi/*`: what the thread-based Pi tab needs besides threads, for logins with host access (`backend.identity.HOST_CAPABILITY`).

- `repo` is a name from `repository_index.list_repositories` (folders under `~/git` and `~/dev`, Git checkouts under `~`),
  resolved to the session folder here (`repository_index.resolve`)
- `GET /repos` orders repositories by the user's agent threads (`lib.threads.user_threads`): the most recently
  updated thread per repository first; the engine down keeps the discovery order
- `GET /agents`: the agents a thread can start with on this host (contract thread-agents), genai-host's list unchanged
- `GET /files` answers the composer's `@` completion itself: the folder's files, ignore-aware as the file tree lists
  them (`lib.host_files.file_walk`), never above the folder; also takes an absolute `cwd` for workbench chats: inside the file
  roots or the workbench folder only
- `POST /pastes` stores a video pasted into a Pi composer in the session folder's `.pi/pastes/` (`lib.threads.pi_pastes`), the
  composer mentions it and the user's Pi extension `~/.pi/agent/extensions/video-paste.ts` (from `~/.os`) previews it
- `GET /packages`: the `packages` of Pi's user `settings.json` (read only), for the installed marks of the store's Pi packages tab
- `/findings/panel`, `details`, `dismiss`, `reopen`, `clean-up`: the Findings panel's relay (contract findings-panel);
  `repo` is a folder, answered for by its primary checkout, and only refs of that repository's explorations pass
- `/memory/tree`, `/memory/topic`, `/memory/edit`: the Memory window's relay to genai-host's user memory routes
  (contract user-memory-wiring); genai-host's answers, and its refusal status with its `{code, message}` body, pass
  through unchanged. Memory exists only for the host, hence these routes too sit behind host access
- `/zettelkasten/*`: the same relay to genai-host's zettelkasten routes, the user's folder of notes on this host

Host code execution: `host_access_only` on every route.
"""

import asyncio
import base64
from collections.abc import Awaitable
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import re
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, JsonValue

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from backend.routes.deps import Secrets, get_document_store, get_file_roots, get_thread_imports, get_thread_owners, saved_plot
import config
from lib.assistant import plot_image
from lib.foundation import git, git_worktree
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_walk import walk_files
from lib.model_access import genai_host
from lib.storage.data_store import DataStore
from lib.threads import engine, pi_pastes, repository_index, user_threads
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadOwners

# Keeps a listing of a huge folder bounded when the request names no limit.
MAX_COMPLETION_FILES = 20_000
# Rendered map pages and repomix dumps would crowd out the files a user means.
GENERATED_FILE = re.compile(r"(^|/)\.docs/map/|(^|/)repomix-output[^/]*$")


router = APIRouter(prefix="/api/pi", tags=["pi"])
http_router = APIRouter(dependencies=[host_access_only("pi")])


class RepositoryOut(BaseModel):
    """A checkout and the folder that holds its worktrees, which need not exist."""

    name: str
    path: str
    worktrees_path: str


class FileMatch(BaseModel):
    """A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks."""

    path: str
    score: float = 0


class FileList(BaseModel):
    files: list[FileMatch]


class PastedVideo(BaseModel):
    """A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`)."""

    path: str
    mention: str


def _cwd(repo: str) -> str:
    folder = repository_index.resolve(repo)
    if folder is None:
        raise HTTPException(status_code=404, detail=f"Unknown repository {repo}")
    return str(folder)


class InstalledPackage(BaseModel):
    """A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source."""

    source: str
    npm: str | None


def _installed_packages() -> list[InstalledPackage]:
    path = config.pi_agent_dir() / "settings.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Cannot read {path}: {exc}") from exc
    entries = settings.get("packages", []) if isinstance(settings, dict) else []
    sources = [entry if isinstance(entry, str) else entry.get("source") for entry in entries if isinstance(entry, (str, dict))]
    # `npm:@scope/name@1.2.3` -> `@scope/name`: the version pin is not part of the name.
    return [
        InstalledPackage(source=source, npm=re.sub(r"(?<=.)@[^/]*$", "", source[4:]) if source.startswith("npm:") else None)
        for source in sources if isinstance(source, str)
    ]


@http_router.get("/packages")
async def get_packages() -> list[InstalledPackage]:
    return await asyncio.to_thread(_installed_packages)


@http_router.get("/agents")
async def get_agents() -> list[engine.AgentChoice]:
    """The agents a thread can start with, the owner's own first."""
    return await engine.agents()


@http_router.get("/repos")
async def get_repositories(
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
    secrets: Secrets,
) -> list[RepositoryOut]:
    """Start folders, the most recently used (newest thread activity) first, never-used ones after.

    Worktrees in `~/git/worktrees` are left out: the sidebar lists them under their clone, and their sessions belong to it.
    """
    worktrees = repository_index.REPOSITORIES_ROOT / "worktrees"
    repositories = [
        repository for repository in await asyncio.to_thread(repository_index.list_repositories)
        if not Path(repository.path).is_relative_to(worktrees)
    ]
    try:
        threads = await user_threads.list_threads(owners, imports, secrets)
    except (engine.EngineUnavailable, engine.EngineBadResponse):
        threads = []  # no usage history without the engine: keep the discovery order
    last_used: dict[str, str] = {}
    for thread in threads:
        last_used[thread.cwd] = max(last_used.get(thread.cwd, ""), thread.updated_at)
    repositories.sort(key=lambda repository: last_used.get(repository.path, ""), reverse=True)  # stable: ties keep order
    return [
        RepositoryOut(
            name=repository.name,
            path=repository.path,
            worktrees_path=str(git_worktree.factory_worktrees_folder(Path(repository.path))),
        )
        for repository in repositories
    ]


def _allowed_cwd(cwd: str, roots: FileRoots) -> str:
    """The absolute folder *cwd* resolved, 400 when relative, 404 unless it is a folder in the file roots or the workbench."""
    folder = Path(cwd)
    if not folder.is_absolute():
        raise HTTPException(status_code=400, detail="cwd must be absolute")
    folder = folder.resolve()
    if not folder.is_dir() or not (folder.is_relative_to(config.WORKBENCH.resolve()) or roots.contains(folder)):
        raise HTTPException(status_code=404, detail=f"Unknown folder {cwd}")
    return str(folder)


def _completion_files(folder: Path, limit: int) -> list[str]:
    """Paths relative to *folder* of the files the file tree lists below it, generated ones left out, at most *limit*."""
    relative_paths = (Path(entry.path).relative_to(folder).as_posix() for entry in walk_files(folder))
    candidates = (path for path in relative_paths if not GENERATED_FILE.search(path))
    return list(islice(candidates, limit))


@http_router.get("/files")
async def get_files(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    repo: str | None = None,
    cwd: str | None = None,
    limit: int | None = Query(default=None, ge=1, le=500),
) -> FileList:
    """Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: unranked (the UI
    ranks it), cut to *limit* when given."""
    if (repo is None) == (cwd is None):
        raise HTTPException(status_code=400, detail="Give either repo or cwd")
    folder = await asyncio.to_thread(_cwd, repo) if repo is not None else await asyncio.to_thread(_allowed_cwd, cwd, roots)
    paths = await asyncio.to_thread(_completion_files, Path(folder), limit or MAX_COMPLETION_FILES)
    return FileList(files=[FileMatch(path=path) for path in paths])


@http_router.post("/pastes")
async def post_paste(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    file: Annotated[UploadFile, File()],
    repo: str | None = None,
    cwd: str | None = None,
) -> PastedVideo:
    """Store a video pasted into the composer of a session in *repo* or the absolute folder *cwd* as
    `.pi/pastes/<YYYYMMDD-HHMMSS>-<name>.<ext>`. Unknown folder 404, no mp4/webm/mov/mkv 400, over 200 MB 413."""
    if (repo is None) == (cwd is None):
        raise HTTPException(status_code=400, detail="Give either repo or cwd")
    filename = file.filename or ""
    with http_errors((ValueError, 400, None)):
        suffix = pi_pastes.paste_suffix(filename, file.content_type)
    content = await file.read(pi_pastes.MAX_PASTE_BYTES + 1)
    if len(content) > pi_pastes.MAX_PASTE_BYTES:
        raise HTTPException(status_code=413, detail="Videos are at most 200 MB")
    folder = Path(await asyncio.to_thread(_cwd, repo) if repo is not None else cwd or "")
    mention = pi_pastes.paste_mention(filename, suffix, datetime.now())
    with http_errors(
        (pi_pastes.UnknownFolder, 404, None),
        (FileExistsError, 409, "A paste with that name exists already"),
        (ValueError, 400, None),
    ):
        stored = await asyncio.to_thread(pi_pastes.store_paste, roots, folder, mention, content)
    return PastedVideo(path=str(stored), mention=mention.as_posix())


class MemoryEditRequest(BaseModel):
    """The plugin's `TopicEdit` list, passed on unchecked: the plugin answers a bad edit in its result."""

    edits: list[dict[str, JsonValue]]


async def _relayed_store[Answer](answer: Awaitable[Answer]) -> Answer | JSONResponse:
    """*answer*, or genai-host's refusal with its own status and `{code, message}` body."""
    try:
        return await answer
    except genai_host.GenaiHostRejected as exc:
        return JSONResponse(status_code=exc.status, content=exc.body)


@http_router.get("/memory/tree", response_model=list[genai_host.TopicNode])
async def get_memory_tree(path: str | None = None) -> list[genai_host.TopicNode] | JSONResponse:
    """The user memory's topics below *path*, the whole tree without it."""
    return await _relayed_store(genai_host.memory_tree(path))


@http_router.get("/memory/topic", response_model=genai_host.Topic)
async def get_memory_topic(path: str | None = None) -> genai_host.Topic | JSONResponse:
    """The user memory's topic *path* with its facts."""
    return await _relayed_store(genai_host.memory_topic(path))


@http_router.post("/memory/edit", response_model=genai_host.EditResults, response_model_exclude_none=True)
async def post_memory_edit(request: MemoryEditRequest) -> genai_host.EditResults | JSONResponse:
    """Apply *edits* to the user memory as the user, one result per edit."""
    return await _relayed_store(genai_host.memory_edit(list(request.edits)))


class ZettelkastenNoteName(BaseModel):
    name: str


class ZettelkastenEdit(ZettelkastenNoteName):
    source: str
    replaced: str


class ZettelkastenMove(ZettelkastenNoteName):
    folder: str


class ZettelkastenPlot(BaseModel):
    """The key of a saved plot."""

    plot: str


class ZettelkastenFolderName(BaseModel):
    folder: str


class ZettelkastenFolderRename(ZettelkastenFolderName):
    to: str


@http_router.get("/zettelkasten/notes", response_model=list[genai_host.ZettelkastenEntry])
async def get_zettelkasten_notes(query: str = "") -> list[genai_host.ZettelkastenEntry] | JSONResponse:
    """The zettelkasten's notes that match every regular expression in *query*, all of them without one."""
    return await _relayed_store(genai_host.zettelkasten_notes(query))


@http_router.post("/zettelkasten/plot", response_model=genai_host.ZettelkastenImage)
async def post_zettelkasten_plot(
    request: ZettelkastenPlot, docs: DataStore = Depends(get_document_store), roots: FileRoots = Depends(get_file_roots)
) -> genai_host.ZettelkastenImage | JSONResponse:
    """Store a saved plot as a still image in the zettelkasten; the caller puts its reference into a note."""
    name, figure = await asyncio.to_thread(saved_plot, request.plot, docs, roots)
    with http_errors((plot_image.PlotImageFailed, 422, None)):
        image = await plot_image.render(figure, "png")
    file_name = f"{plot_image.file_stem(name)}-{datetime.now():%Y%m%d-%H%M%S}.png"
    return await _relayed_store(genai_host.zettelkasten_save_image(file_name, base64.b64encode(image).decode()))


@http_router.get("/zettelkasten/image", response_class=Response)
async def get_zettelkasten_image(name: str) -> Response:
    """The PNG *name* of the zettelkasten's `imgs` folder."""
    answer = await _relayed_store(genai_host.zettelkasten_image(name))
    if isinstance(answer, JSONResponse):
        return answer
    return Response(base64.b64decode(answer.data), media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


@http_router.get("/zettelkasten/note", response_model=genai_host.ZettelkastenNote)
async def get_zettelkasten_note(name: str) -> genai_host.ZettelkastenNote | JSONResponse:
    """The note *name* with its text."""
    return await _relayed_store(genai_host.zettelkasten_note(name))


@http_router.post("/zettelkasten/read", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_read(note: ZettelkastenNoteName) -> genai_host.ZettelkastenDone | JSONResponse:
    """Mark a note as read."""
    return await _relayed_store(genai_host.zettelkasten_mark_read(note.name))


@http_router.post("/zettelkasten/delete", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_delete(note: ZettelkastenNoteName) -> genai_host.ZettelkastenDone | JSONResponse:
    """Delete a note from disk."""
    return await _relayed_store(genai_host.zettelkasten_delete(note.name))


@http_router.post("/zettelkasten/edit", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_edit(edit: ZettelkastenEdit) -> genai_host.ZettelkastenDone | JSONResponse:
    """Replace a note's file, header included, with what the user wrote; refused when it changed since they read it."""
    return await _relayed_store(genai_host.zettelkasten_edit(edit.name, edit.source, edit.replaced))


@http_router.post("/zettelkasten/move", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_move(move: ZettelkastenMove) -> genai_host.ZettelkastenDone | JSONResponse:
    """Move a note into a folder, created when missing; "" leaves it unsorted."""
    return await _relayed_store(genai_host.zettelkasten_move(move.name, move.folder))


@http_router.get("/zettelkasten/folders", response_model=list[str])
async def get_zettelkasten_folders() -> list[str] | JSONResponse:
    """The zettelkasten's folders, the empty ones too."""
    return await _relayed_store(genai_host.zettelkasten_folders())


@http_router.post("/zettelkasten/folders/create", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_folder(folder: ZettelkastenFolderName) -> genai_host.ZettelkastenDone | JSONResponse:
    """Create an empty folder."""
    return await _relayed_store(genai_host.zettelkasten_create_folder(folder.folder))


@http_router.post("/zettelkasten/folders/rename", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_folder_rename(rename: ZettelkastenFolderRename) -> genai_host.ZettelkastenDone | JSONResponse:
    """Rename a folder; links to its notes keep working."""
    return await _relayed_store(genai_host.zettelkasten_rename_folder(rename.folder, rename.to))


@http_router.post("/zettelkasten/folders/delete", response_model=genai_host.ZettelkastenDone)
async def post_zettelkasten_folder_delete(folder: ZettelkastenFolderName) -> genai_host.ZettelkastenDone | JSONResponse:
    """Delete an empty folder."""
    return await _relayed_store(genai_host.zettelkasten_delete_folder(folder.folder))


async def _primary_checkout(repo: str) -> Path:
    """The primary checkout of the repository at folder *repo*, the folder itself outside a work tree."""
    folder = Path(repo)
    return await asyncio.to_thread(git.main_checkout, folder) or folder


class FindingsRepoRequest(BaseModel):
    repo: str


class FindingsRequest(FindingsRepoRequest):
    findings: list[genai_host.FindingRef]


class DismissFindingsRequest(FindingsRequest):
    reason: str


def _is_exploration_of(exploration: str, repository: str) -> bool:
    prefix = f"{repository}/explorations/"
    name = exploration.removeprefix(prefix)
    return exploration.startswith(prefix) and name not in ("", ".", "..") and "/" not in name


def _refuse_foreign_refs(findings: list[genai_host.FindingRef], repository: str) -> None:
    foreign = next((ref.exploration for ref in findings if not _is_exploration_of(ref.exploration, repository)), None)
    if foreign is not None:
        detail = f"{foreign!r} is not an exploration of the repository {repository!r}: expected {repository}/explorations/<name>"
        raise HTTPException(status_code=400, detail=detail)


@http_router.get("/findings/panel", response_model=genai_host.FindingsPanel)
async def get_findings_panel(
    repo: str,
    session: Annotated[list[str] | None, Query()] = None,
    exploration: str | None = None,
    open_sections: Annotated[list[genai_host.PanelSection] | None, Query(alias="open")] = None,
) -> genai_host.FindingsPanel | JSONResponse:
    """The Findings panel of the repository at folder *repo*; *open* names the collapsed sections to fill."""
    checkout = await _primary_checkout(repo)
    return await _relayed_store(genai_host.findings_panel(checkout.name, checkout, session, exploration, open_sections))


@http_router.post("/findings/details", response_model=genai_host.FindingDetailsList)
async def post_finding_details(request: FindingsRequest) -> genai_host.FindingDetailsList | JSONResponse:
    checkout = await _primary_checkout(request.repo)
    _refuse_foreign_refs(request.findings, checkout.name)
    return await _relayed_store(genai_host.finding_details(checkout, request.findings))


@http_router.post("/findings/dismiss", response_model=genai_host.Acknowledged)
async def post_dismiss_findings(request: DismissFindingsRequest) -> genai_host.Acknowledged | JSONResponse:
    checkout = await _primary_checkout(request.repo)
    _refuse_foreign_refs(request.findings, checkout.name)
    return await _relayed_store(genai_host.dismiss_findings(request.findings, request.reason))


@http_router.post("/findings/reopen", response_model=genai_host.Acknowledged)
async def post_reopen_findings(request: FindingsRequest) -> genai_host.Acknowledged | JSONResponse:
    checkout = await _primary_checkout(request.repo)
    _refuse_foreign_refs(request.findings, checkout.name)
    return await _relayed_store(genai_host.reopen_findings(request.findings))


@http_router.post("/findings/clean-up", response_model=genai_host.Acknowledged)
async def post_findings_clean_up(request: FindingsRepoRequest) -> genai_host.Acknowledged | JSONResponse:
    checkout = await _primary_checkout(request.repo)
    return await _relayed_store(genai_host.start_findings_clean_up(checkout.name, checkout))


router.include_router(http_router)
