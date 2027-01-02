"""`/api/pi/*`: what the agent tab needs besides threads: repositories, files, pastes, findings, user memory and notes.

Only for logins with host access.
"""

import asyncio
import base64
from collections.abc import Awaitable
from datetime import datetime
from itertools import islice
import json
import logging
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
from lib.model_access.generated_models import ZettelkastenDone, ZettelkastenEntry, ZettelkastenNote
from lib.storage.data_store import DataStore
from lib.threads import engine, pi_pastes, repository_index, user_threads
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadOwners

log = logging.getLogger(__name__)

MAX_COMPLETION_FILES = 500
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
    """A file, `path` relative to the folder."""

    path: str


class FileList(BaseModel):
    files: list[FileMatch]


class PastedVideo(BaseModel):
    """A stored paste: `path` absolute, `mention` relative to the session folder."""

    path: str
    mention: str


def _cwd(repo: str) -> str:
    folder = repository_index.resolve(repo)
    if folder is None:
        raise HTTPException(status_code=404, detail=f"Unknown repository {repo}")
    return str(folder)


class InstalledPackage(BaseModel):
    """A package of Pi's user settings: its source as written, and the npm name of an `npm:` source."""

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
    """Folders a thread can start in, the most recently used first. Worktrees in `~/git/worktrees` are left out."""
    worktrees = repository_index.REPOSITORIES_ROOT / "worktrees"
    repositories = [
        repository for repository in await asyncio.to_thread(repository_index.list_repositories)
        if not Path(repository.path).is_relative_to(worktrees)
    ]
    try:
        threads = await user_threads.list_threads(owners, imports, secrets)
    except (engine.EngineUnavailable, engine.EngineBadResponse) as error:
        log.warning("The repositories are not ordered by their last use: %s", error)
        threads = []
    last_used: dict[str, str] = {}
    for thread in threads:
        last_used[thread.cwd] = max(last_used.get(thread.cwd, ""), thread.updated_at)
    repositories.sort(key=lambda repository: last_used.get(repository.path, ""), reverse=True)
    return [
        RepositoryOut(
            name=repository.name,
            path=repository.path,
            worktrees_path=str(git_worktree.factory_worktrees_folder(Path(repository.path))),
        )
        for repository in repositories
    ]


def _allowed_cwd(cwd: str, roots: FileRoots) -> str:
    """The absolute folder *cwd* resolved, refused unless it is a folder in the file roots or the workbench."""
    folder = Path(cwd)
    if not folder.is_absolute():
        raise HTTPException(status_code=400, detail="cwd must be absolute")
    folder = folder.resolve()
    if not folder.is_dir() or not (folder.is_relative_to(config.WORKBENCH.resolve()) or roots.contains(folder)):
        raise HTTPException(status_code=404, detail=f"Unknown folder {cwd}")
    return str(folder)


def _completion_files(folder: Path, limit: int) -> list[str]:
    """Paths relative to *folder* of the files the file tree lists below it, generated ones left out."""
    relative_paths = (Path(entry.path).relative_to(folder).as_posix() for entry in walk_files(folder))
    candidates = (path for path in relative_paths if not GENERATED_FILE.search(path))
    return list(islice(candidates, limit))


@http_router.get("/files")
async def get_files(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    repo: str | None = None,
    cwd: str | None = None,
    limit: int = Query(default=MAX_COMPLETION_FILES, ge=1, le=MAX_COMPLETION_FILES),
) -> FileList:
    """Files of the repository `repo`, or of the absolute folder `cwd`, unranked."""
    if (repo is None) == (cwd is None):
        raise HTTPException(status_code=400, detail="Give either repo or cwd")
    folder = await asyncio.to_thread(_cwd, repo) if repo is not None else await asyncio.to_thread(_allowed_cwd, cwd, roots)
    paths = await asyncio.to_thread(_completion_files, Path(folder), limit)
    return FileList(files=[FileMatch(path=path) for path in paths])


@http_router.post("/pastes")
async def post_paste(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    file: Annotated[UploadFile, File()],
    repo: str | None = None,
    cwd: str | None = None,
) -> PastedVideo:
    """Store an mp4, webm, mov or mkv video of at most 200 MB in the repository `repo` or the absolute folder `cwd`."""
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
    """Edits of the user memory; a bad one is answered in its result."""

    edits: list[dict[str, JsonValue]]


async def _relayed_store[Answer](answer: Awaitable[Answer]) -> Answer | JSONResponse:
    """*answer*, or genai-host's refusal with its own status and `{code, message}` body."""
    try:
        return await answer
    except genai_host.GenaiHostRejected as exc:
        return JSONResponse(status_code=exc.status, content=exc.body)


@http_router.get("/memory/tree", response_model=list[genai_host.TopicNode])
async def get_memory_tree(path: str | None = None) -> list[genai_host.TopicNode] | JSONResponse:
    """The user memory's topics below `path`, the whole tree without it."""
    return await _relayed_store(genai_host.memory_tree(path))


@http_router.get("/memory/topic", response_model=genai_host.Topic)
async def get_memory_topic(path: str | None = None) -> genai_host.Topic | JSONResponse:
    return await _relayed_store(genai_host.memory_topic(path))


@http_router.post("/memory/edit", response_model=genai_host.EditResults, response_model_exclude_none=True)
async def post_memory_edit(request: MemoryEditRequest) -> genai_host.EditResults | JSONResponse:
    """Apply edits to the user memory as the user, one result per edit."""
    return await _relayed_store(genai_host.memory_edit(list(request.edits)))


class ZettelkastenNoteName(BaseModel):
    name: str


class ZettelkastenEdit(ZettelkastenNoteName):
    source: str
    replaced: str


class ZettelkastenMove(ZettelkastenNoteName):
    folder: str


class ZettelkastenPlot(BaseModel):
    plot: str
    """The key of a saved plot."""


class ZettelkastenFolderName(BaseModel):
    folder: str


class ZettelkastenFolderRename(ZettelkastenFolderName):
    to: str


@http_router.get("/zettelkasten/notes", response_model=list[ZettelkastenEntry])
async def get_zettelkasten_notes(query: str = "") -> list[ZettelkastenEntry] | JSONResponse:
    """The zettelkasten's notes that match every regular expression in `query`, all of them without one."""
    return await _relayed_store(genai_host.relay("GET", "/zettelkasten/notes", list[ZettelkastenEntry], params={"query": query}))


@http_router.post("/zettelkasten/plot", response_model=genai_host.ZettelkastenImage)
async def post_zettelkasten_plot(
    request: ZettelkastenPlot, docs: DataStore = Depends(get_document_store), roots: FileRoots = Depends(get_file_roots)
) -> genai_host.ZettelkastenImage | JSONResponse:
    """Store a saved plot as a still image in the zettelkasten and answer the reference that shows it in a note."""
    name, figure = await asyncio.to_thread(saved_plot, request.plot, docs, roots)
    with http_errors((plot_image.PlotImageFailed, 422, None)):
        image = await plot_image.render(figure, "png")
    file_name = f"{plot_image.file_stem(name)}-{datetime.now():%Y%m%d-%H%M%S}.png"
    return await _relayed_store(genai_host.zettelkasten_save_image(file_name, base64.b64encode(image).decode()))


@http_router.get("/zettelkasten/image", response_class=Response)
async def get_zettelkasten_image(name: str) -> Response:
    answer = await _relayed_store(genai_host.zettelkasten_image(name))
    if isinstance(answer, JSONResponse):
        return answer
    return Response(base64.b64decode(answer.data), media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


@http_router.get("/zettelkasten/note", response_model=ZettelkastenNote)
async def get_zettelkasten_note(name: str) -> ZettelkastenNote | JSONResponse:
    return await _relayed_store(genai_host.relay("GET", "/zettelkasten/note", ZettelkastenNote, params={"name": name}))


@http_router.post("/zettelkasten/read", response_model=ZettelkastenDone)
async def post_zettelkasten_read(note: ZettelkastenNoteName) -> ZettelkastenDone | JSONResponse:
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/read", ZettelkastenDone, body=note))


@http_router.post("/zettelkasten/delete", response_model=ZettelkastenDone)
async def post_zettelkasten_delete(note: ZettelkastenNoteName) -> ZettelkastenDone | JSONResponse:
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/delete", ZettelkastenDone, body=note))


@http_router.post("/zettelkasten/edit", response_model=ZettelkastenDone)
async def post_zettelkasten_edit(edit: ZettelkastenEdit) -> ZettelkastenDone | JSONResponse:
    """Replace a note's file, header included, with what the user wrote; refused when it changed since they read it."""
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/edit", ZettelkastenDone, body=edit))


@http_router.post("/zettelkasten/move", response_model=ZettelkastenDone)
async def post_zettelkasten_move(move: ZettelkastenMove) -> ZettelkastenDone | JSONResponse:
    """Move a note into a folder, created when missing; "" leaves it unsorted."""
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/move", ZettelkastenDone, body=move))


@http_router.get("/zettelkasten/folders", response_model=list[str])
async def get_zettelkasten_folders() -> list[str] | JSONResponse:
    """The zettelkasten's folders, the empty ones too."""
    return await _relayed_store(genai_host.relay("GET", "/zettelkasten/folders", list[str]))


@http_router.post("/zettelkasten/folders/create", response_model=ZettelkastenDone)
async def post_zettelkasten_folder(folder: ZettelkastenFolderName) -> ZettelkastenDone | JSONResponse:
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/folders/create", ZettelkastenDone, body=folder))


@http_router.post("/zettelkasten/folders/rename", response_model=ZettelkastenDone)
async def post_zettelkasten_folder_rename(rename: ZettelkastenFolderRename) -> ZettelkastenDone | JSONResponse:
    """Rename a folder; links to its notes keep working."""
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/folders/rename", ZettelkastenDone, body=rename))


@http_router.post("/zettelkasten/folders/delete", response_model=ZettelkastenDone)
async def post_zettelkasten_folder_delete(folder: ZettelkastenFolderName) -> ZettelkastenDone | JSONResponse:
    """Delete an empty folder."""
    return await _relayed_store(genai_host.relay("POST", "/zettelkasten/folders/delete", ZettelkastenDone, body=folder))


async def _primary_checkout(repo: str) -> Path:
    """The primary checkout of the repository at folder *repo*, the folder itself outside a repository."""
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
    """The Findings panel of the repository at folder `repo`; `open` names the collapsed sections to fill."""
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
