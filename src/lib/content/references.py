"""What stored items reference, and the cleanup every delete runs to drop derived data nothing references any more.

Holders of references, read from `documents.meta` so no body is scanned per delete:
- chats: each attachment's `vaultPath`, plus the library copy `PDFs/<name>` of a PDF attachment (`ChatStore`)
- projects: the `files` of their `project.json`
- canvases: frame and attachment paths, nested inline canvases included (written by `CanvasMutationStore`).
  Notes canvases always hold theirs, project canvases only while a chat, project or held canvas references them
- chat uploads: a PDF upload holds its library copy
- chat uploads are held by every chat whose messages show them: a branch copies its parent's messages, a merge the branch's.
  They are compared by chat ID and file name (`upload_id`), as URLs keep the project slug and server of upload time.
  While a stored chat cannot be read, or shows an attachment of that name without telling where it lies, an upload stays
- sandbox files are held by every chat whose messages show them, and by sandbox records: `SandboxFiles` deletes them

Derived data, deleted once unused: library PDFs `PDFs/<name>`, PDF annotation canvases `pdf-annotation/<sha256>.canvas`
(their mutation log and share rows follow by foreign key) and project documents `project/<slug>/document/...`. MinerU
output is never deleted. A workbench document folder `<WORKBENCH>/<kind>/<slug>/<folder>` is app-created, so releasing a
path inside it deletes the whole folder and its chat links (`lib.content.workbench_links`) once no project references anything
inside it. An annotation canvas stays while any stored or referenced host PDF has its hash, or a host file
recorded in its meta `hosts` (opened with it from the file tree) still does. Host files are only hashed, never written.

`python -m lib.content.references --dry-run` lists, per user, what earlier deletes left behind.
The dry run also lists sandbox state of unstored chats.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
import hashlib
import logging
from pathlib import Path, PurePosixPath
import shutil
from typing import TYPE_CHECKING

from psycopg_pool import ConnectionPool

import config
from lib.content.chat_store import ChatStore
from lib.content.sandbox_store import SandboxStore
from lib.content.workbench import KINDS
from lib.content.workbench_links import SessionLinks
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.changes import UserScope
from lib.storage.data_store import DataStore, InvalidStorageKey, Meta, validate_key
from lib.storage.db_schema import database_url
from lib.storage.json_docs import JsonDocs
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import (
    ATTACHMENT,
    CHAT,
    NOTE,
    PDF_ANNOTATION,
    PDFS,
    PROJECT,
    PROJECT_JSON,
    SANDBOX,
    chat_upload_prefix,
    library_pdf,
    parse_sandbox_key,
    pdf_annotations,
    sandbox_asset,
    upload_id,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

log = logging.getLogger(__name__)

_CANVAS = ".canvas"
# Current canvases keep `frames` and `attachments`, older ones `pages`, `imageEmbeds` and `pdfEmbeds`.
_CANVAS_COLLECTIONS = ("frames", "attachments", "pages", "imageEmbeds", "pdfEmbeds")
_PDF_MIME = "application/pdf"
_REMEMBERED_HOST_HASHES = 4096


@lru_cache(maxsize=_REMEMBERED_HOST_HASHES)
def _file_sha256(path: str, modified_ns: int, size_bytes: int) -> str:  # noqa: ARG001 (the cache key)
    """SHA-256 of the file at *path*, read again only for another modification time or size. A failed read is not remembered."""
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def canvas_refs(document: object) -> list[str]:
    """Paths the frames and attachments of a parsed canvas point at, nested inline canvases included."""
    found: set[str] = set()
    pending = [document]
    while pending:
        current = pending.pop()
        if not isinstance(current, dict):
            continue
        for collection in _CANVAS_COLLECTIONS:
            items = current.get(collection)
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict):
                    continue
                if isinstance(path := item.get("path"), str) and path:
                    found.add(path)
                pending.append(item.get("canvas"))
    return sorted(found)


def canvas_meta(document: object) -> Meta:
    """The meta stored beside a canvas: its references."""
    return {"refs": canvas_refs(document)}


def _project_meta(project: object) -> Meta:
    """The meta stored beside a `project.json`: its files, plain paths or `{"path", "name"}` entries."""
    files = project.get("files") if isinstance(project, dict) else None
    paths = {entry.get("path") if isinstance(entry, dict) else entry for entry in files} if isinstance(files, list) else set()
    return {"refs": sorted(path for path in paths if isinstance(path, str) and path)}


def _is_canvas(key: str) -> bool:
    return key.endswith(_CANVAS)


def _is_project_json(key: str) -> bool:
    return PurePosixPath(key).name == PROJECT_JSON


def _is_pdf(name: str) -> bool:
    return name.lower().endswith(".pdf")


def _is_host(path: str) -> bool:
    return path.startswith("/")


def _inside(path: Path, folder: Path) -> bool:
    """Whether *path* is *folder* or lies inside it, compared by name."""
    return path == folder or folder in path.parents


def _workbench_folder(path: Path) -> Path | None:
    """The document folder `<WORKBENCH>/<kind>/<slug>/<folder>` holding *path*, None for any path outside one."""
    try:
        parts = path.relative_to(config.WORKBENCH).parts
    except ValueError:
        return None
    if len(parts) < 3 or parts[0] not in KINDS or any(part.startswith(".") or part == ".." for part in parts[1:3]):
        return None
    return config.WORKBENCH.joinpath(*parts[:3])


def _under(key: str, prefix: str) -> bool:
    return key.startswith(f"{prefix}/")


def _name(key: str) -> str:
    return PurePosixPath(key).name


def is_project_document(key: str) -> bool:
    parts = key.split("/")
    return len(parts) >= 4 and parts[0] == PROJECT and parts[2] == "document"


def _deletable(key: str) -> bool:
    """Whether *key* is derived data a release may delete once nothing uses it."""
    return _under(key, PDFS) or _under(key, PDF_ANNOTATION) or is_project_document(key)


def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str:
    """The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it."""
    key = pdf_annotations(sha256)
    if not docs.exists(key):
        docs.write_bytes(key, b"", meta={"refs": [], "hosts": [host]} if host else None)
        return key
    if host is None:
        return key
    # Read the hash first: meta written against it is dropped when the canvas changed since.
    content_sha256 = docs.sha256(key)
    meta = JsonDocs(docs).list_meta(PDF_ANNOTATION, lambda found: found == key, canvas_meta, require=("refs",)).get(key) or {}
    hosts = meta.get("hosts", [])
    if host not in hosts:
        docs.write_meta({key: ({**meta, "hosts": sorted({*hosts, host})}, content_sha256)})
    return key


@dataclass
class Released:
    """What a delete let go of, cleaned up by `References.release` once the delete committed.

    - `owned` keys are the deleted item's own data and go, except an upload another chat shows
    - `refs` go only once nothing uses them
    - `chats` are deleted chats `(chat_id, project slug)`, whose uploads go unless a stored chat shows them
    - `uploads` are what the deleted chats showed (`upload_id`), gone once no chat shows them and their own chat is gone too
    - `sandbox_assets` are the SHA-256 of the sandbox files the deleted chats showed, released by `ChatCleanup`
    """

    owned: set[str] = field(default_factory=set)
    refs: set[str] = field(default_factory=set)
    chats: list[tuple[str, str | None]] = field(default_factory=list)
    uploads: set[str] = field(default_factory=set)
    sandbox_assets: set[str] = field(default_factory=set)

    def chat(self, chat_id: str, slug: str | None, refs: Iterable[str], uploads: Iterable[str] = ()) -> None:
        """Record a deleted chat, the references its attachments held and the uploads it showed."""
        self.chats.append((chat_id, slug))
        self.refs.update(refs)
        self.uploads.update(uploads)


@dataclass
class _Usage:
    """What the stored items use right now."""

    reachable: set[str]
    pdf_names: set[str]
    hashes: Callable[[], set[str]]
    hosted: Callable[[str], bool]

    def uses(self, key: str) -> bool:
        if _under(key, PDFS):
            return _name(key) in self.pdf_names
        if _under(key, PDF_ANNOTATION):
            return _name(key).removesuffix(_CANVAS) in self.hashes() or self.hosted(key)
        return key in self.reachable


class _Holders:
    """The stored holders of references, each read on first use and kept for one release or orphan scan.

    Everything the release deletes goes into its `gone`, which `References._usage` filters by, so later rounds see
    what a new read would.
    """

    def __init__(self, docs: DataStore, chats: ChatStore, assets: AssetStore) -> None:
        self._docs, self._json, self._chats, self._assets = docs, JsonDocs(docs), chats, assets

    @cached_property
    def chat_metas(self) -> list[Meta | None]:
        """The meta of every stored chat, None for an unreadable one."""
        return list(self._chats.tree_metas().values())

    @cached_property
    def roots(self) -> set[str]:
        """What chats and projects reference."""
        projects = self._json.list_meta(CHAT, _is_project_json, _project_meta, require=("refs",))
        return {ref for meta in (*self.chat_metas, *projects.values()) if meta for ref in meta["refs"]}

    @cached_property
    def chat_ids(self) -> set[str]:
        """The IDs of the stored chats."""
        return {meta["chat_id"] for meta in self.chat_metas if meta and meta["chat_id"]}

    @cached_property
    def _chats_showing(self) -> dict[str, list[str | None]]:
        """The IDs of the stored chats showing each upload, once per chat file."""
        showing: dict[str, list[str | None]] = {}
        for meta in self.chat_metas:
            for upload in meta["uploads"] if meta else ():
                showing.setdefault(upload, []).append(meta["chat_id"])
        return showing

    def shows_upload(self, key: str, *, beside_own_chat: bool = False) -> bool:
        """Whether a stored chat shows the upload at *key*, or cannot be ruled out.

        *beside_own_chat* leaves out the one chat it was uploaded in: that chat is saved without the attachment only later.
        """
        upload = upload_id(key)
        if upload is None:
            return False
        if None in self.chat_metas:
            return True
        chats = [*self._chats_showing.get(upload, ()), *self._chats_showing.get(_name(key), ())]
        own_chat = upload.split("/")[0]
        return bool(chats) and not (beside_own_chat and chats == [own_chat])

    @cached_property
    def canvases(self) -> dict[str, list[str]]:
        """The references of every notes and project canvas."""
        metas = [self._json.list_meta(prefix, _is_canvas, canvas_meta, require=("refs",)) for prefix in (NOTE, PROJECT)]
        return {key: meta["refs"] if meta else [] for found in metas for key, meta in found.items()}

    @cached_property
    def uploads(self) -> list[Asset]:
        return self._assets.list(ATTACHMENT, kind="upload")

    @cached_property
    def library(self) -> list[Asset]:
        return self._assets.list(PDFS)

    @cached_property
    def stored_pdfs(self) -> dict[str, str]:
        """The SHA-256 of every PDF stored under notes and projects."""
        return {key: sha256 for prefix in (NOTE, PROJECT) for key, sha256 in self._docs.sha256s(prefix).items() if _is_pdf(key)}

    @cached_property
    def hosts(self) -> dict[str, list[str]]:
        """The host files recorded as opened with each annotation canvas."""
        return {key: meta.get("hosts", []) for key, meta in self._docs.list_meta(PDF_ANNOTATION).items() if meta}


class References:
    """One user's references, and the release of derived data nothing uses any more."""

    def __init__(self, docs: DataStore, assets: AssetStore) -> None:
        self._docs = docs
        self._json = JsonDocs(docs)
        self._chats = ChatStore(data_store=docs)
        self._assets = assets

    def release(self, released: Released) -> list[str]:
        """Delete the owned keys, the deleted chats' uploads, then each released key nothing uses any more, returning the deleted keys.

        An upload a stored chat still shows stays.

        Callers run it after their delete committed, so a failed delete never loses shared data. A failing owned
        delete raises before anything else goes. Later failures are logged, not raised: the item itself is gone,
        and the dry-run report lists what stayed behind.
        """
        gone: set[str] = set()
        holders = _Holders(self._docs, self._chats, self._assets)
        pending = set(released.refs)
        for key in sorted(released.owned):
            if holders.shows_upload(key, beside_own_chat=True):
                continue
            pending |= self._derived(key)
            self._remove(key, gone, dry_run=False)
        try:
            for key in self._released_uploads(released, holders):
                pending |= self._derived(key)
                self._remove(key, gone, dry_run=False)
            self._sweep(pending, gone, holders, dry_run=False)
        except Exception:
            log.exception("Releasing the data of a deleted item failed")
        try:
            self._drop_workbench_folders(released.refs, gone, holders)
        except Exception:
            log.exception("Deleting the workbench folder of a deleted document failed")
        return sorted(gone)

    def _released_uploads(self, released: Released, holders: _Holders) -> list[str]:
        """The uploads of the deleted chats, and those they showed of chats deleted before, that no stored chat shows."""
        prefixes = [chat_upload_prefix(chat_id, slug) for chat_id, slug in released.chats]
        candidates = {asset.logical_path for prefix in prefixes for asset in self._assets.list(prefix)}
        if released.uploads:
            candidates |= {
                asset.logical_path for asset in holders.uploads
                if upload_id(asset.logical_path) in released.uploads and _upload_chat_id(asset.logical_path) not in holders.chat_ids
            }
        return sorted(key for key in candidates if not holders.shows_upload(key))

    def _drop_workbench_folders(self, refs: Iterable[str], gone: set[str], holders: _Holders) -> None:
        """Delete the workbench document folder of each released host path, with its chat link.

        A folder stays while a project references anything inside it.
        """
        folders = {folder for ref in refs if _is_host(ref) and (folder := _workbench_folder(Path(ref))) is not None}
        if not folders:
            return
        reachable = self._usage(holders, gone).reachable
        dropped = [folder for folder in sorted(folders) if not any(_inside(Path(key), folder) for key in reachable if _is_host(key))]
        if dropped:
            # Before the folders go: a refused links file then stops the release with nothing lost.
            SessionLinks(self._docs).forget_inside(dropped)
        for folder in dropped:
            if folder.is_symlink() or folder.is_file():
                folder.unlink(missing_ok=True)
            else:
                shutil.rmtree(folder, ignore_errors=True)
            with suppress(OSError):  # the slug folder still holds other documents
                folder.parent.rmdir()
            gone.add(str(folder))

    def orphans(self) -> list[str]:
        """Derived keys nothing uses any more, as a release of every one of them would delete them. Nothing is deleted."""
        candidates = {asset.logical_path for asset in self._assets.list(PDFS)}
        candidates |= {entry.key for entry in self._docs.list(PDF_ANNOTATION, recursive=True) if not entry.is_dir}
        candidates |= {e.key for e in self._docs.list(PROJECT, recursive=True) if not e.is_dir and is_project_document(e.key)}
        gone: set[str] = set()
        self._sweep(candidates, gone, _Holders(self._docs, self._chats, self._assets), dry_run=True)
        return sorted(gone)

    def orphan_uploads(self) -> list[Asset]:
        """Chat uploads whose chat is not stored and that no stored chat shows, such as uploads of chats never saved."""
        holders = _Holders(self._docs, self._chats, self._assets)
        return [
            asset for asset in self._assets.list(ATTACHMENT)
            if _upload_chat_id(asset.logical_path) not in holders.chat_ids and not holders.shows_upload(asset.logical_path)
        ]

    def orphan_sandbox_chats(self) -> list[str]:
        """Chats with sandbox records but no stored chat, such as chats never saved."""
        chat_ids = {meta["chat_id"] for meta in self._chats.tree_metas().values() if meta}
        entries = self._docs.list(SANDBOX, recursive=True)
        sandbox_ids = {key.chat_id for entry in entries if not entry.is_dir and (key := parse_sandbox_key(entry.key))}
        return sorted(sandbox_ids - chat_ids)

    def sandbox_size(self, chat_id: str) -> int:
        """Stored bytes of the sandbox records of *chat_id* and of the assets they reference."""
        entries = [entry for entry in self._docs.list(f"{SANDBOX}/{chat_id}", recursive=True) if not entry.is_dir]
        scopes = {key.scope for entry in entries if (key := parse_sandbox_key(entry.key))}
        shas = {sha for scope in scopes for sha in SandboxStore(self._docs, scope=scope).referenced_chat_shas(chat_id)}
        assets = [asset for sha in shas if (asset := self._assets.stat(sandbox_asset(sha)))]
        return sum(entry.size or 0 for entry in entries) + sum(asset.size_bytes for asset in assets)

    def size(self, key: str) -> int:
        """Stored bytes of *key*, 0 when it is gone."""
        if assets := self._assets.list(key):
            return sum(asset.size_bytes for asset in assets)
        entry = self._docs.stat(key)
        return (entry.size or 0) if entry is not None and not entry.is_dir else 0

    def _sweep(self, pending: set[str], gone: set[str], holders: _Holders, *, dry_run: bool) -> None:
        """Delete (or with *dry_run* only collect into *gone*) every pending key nothing uses, and what that releases in turn."""
        expanded: set[str] = set()
        # Each round sees the previous round's deletions: a deleted canvas releases what it held, a library PDF its extraction.
        while pending:
            usage = self._usage(holders, gone)
            batch, pending = pending, set()
            for key in sorted(batch):
                if key in gone or usage.uses(key):
                    continue
                if _deletable(key):
                    pending |= self._derived(key)
                    self._remove(key, gone, dry_run=dry_run)
                elif key not in expanded:
                    # A released host path or note leaves what was derived from it.
                    expanded.add(key)
                    pending |= self._derived(key)

    def _usage(self, holders: _Holders, gone: set[str]) -> _Usage:
        """What chats, projects, reachable canvases and uploads use, ignoring the keys in *gone*."""
        canvases = {key: refs for key, refs in holders.canvases.items() if key not in gone}
        roots = holders.roots | {ref for key, refs in canvases.items() if _under(key, NOTE) for ref in refs}
        reachable: set[str] = set()
        queue = list(roots)
        while queue:
            ref = queue.pop()
            if ref not in reachable:
                reachable.add(ref)
                queue.extend(canvases.get(ref, ()))

        uploads = [a for a in holders.uploads if a.logical_path not in gone]
        library = [a for a in holders.library if a.logical_path not in gone]
        pdf_names = {_name(ref) for ref in reachable if (_under(ref, PDFS) or _is_host(ref)) and _is_pdf(ref)}
        pdf_names |= {_name(a.logical_path) for a in uploads if _is_pdf(a.logical_path) or a.mime == _PDF_MIME}
        hashes: set[str] | None = None

        def pdf_hashes() -> set[str]:
            """Hashes of every remaining stored PDF and referenced host PDF, computed on first use."""
            nonlocal hashes
            if hashes is None:
                hashes = {a.sha256 for a in (*uploads, *library)}
                hashes |= {sha256 for key, sha256 in holders.stored_pdfs.items() if key not in gone}
                hashes |= {h for ref in reachable if _is_host(ref) and _is_pdf(ref) and (h := self._host_hash(ref))}
            return hashes

        def hosted(key: str) -> bool:
            """Whether a host file recorded as opened with annotation canvas *key* still has its hash."""
            sha256 = _name(key).removesuffix(_CANVAS)
            return any(self._host_hash(path) == sha256 for path in holders.hosts.get(key, ()))

        return _Usage(reachable, pdf_names, pdf_hashes, hosted)

    def _derived(self, key: str) -> set[str]:
        """Keys derived from *key*, read before it is deleted: a PDF's library copy and annotations, a canvas's references."""
        name = _name(key)
        if _is_host(key):
            return {library_pdf(name), *self._annotations(self._host_hash(key))} if _is_pdf(name) else set()
        try:
            key = validate_key(key)
        except InvalidStorageKey:
            return set()
        asset = self._assets.stat(key)
        if _under(key, PDFS):
            return self._annotations(asset.sha256 if asset else None)
        if asset is not None:
            pdf_upload = _under(key, ATTACHMENT) and (_is_pdf(name) or asset.mime == _PDF_MIME)
            return {library_pdf(name), *self._annotations(asset.sha256)} if pdf_upload else set()
        if not self._docs.is_file(key):
            return set()
        derived = set(canvas_refs(self._json.read(key))) if _is_canvas(key) else set()
        if _is_pdf(name):
            derived |= self._annotations(self._docs.sha256(key))
        return derived

    @staticmethod
    def _annotations(sha256: str | None) -> set[str]:
        return {pdf_annotations(sha256)} if sha256 else set()

    def _host_hash(self, path: str) -> str | None:
        """SHA-256 of the host file at *path*, None when it is missing or unreadable, hashed again only after its stat changed."""
        try:
            stat = Path(path).stat()
            return _file_sha256(path, stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None

    def _remove(self, key: str, gone: set[str], *, dry_run: bool) -> None:
        """Delete the stored data of *key* and add it to *gone*."""
        try:
            key = validate_key(key)
        except InvalidStorageKey:
            return
        assets = [asset.logical_path for asset in self._assets.list(key) if asset.logical_path == key]
        document = not assets and self._docs.is_file(key)
        for stored in assets:
            if not dry_run:
                self._assets.delete(stored)
            gone.add(stored)
        if document:
            if not dry_run:
                self._docs.delete(key)
            gone.add(key)


def _upload_chat_id(key: str) -> str | None:
    """The chat ID of an upload `attachment/chat/<id>/...` or `attachment/project/<slug>/chat/<id>/...`."""
    upload = upload_id(key)
    return upload.split("/")[0] if upload else None


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:.2f} MB"


def main() -> None:
    """Print, per user, the derived data and uploads no stored item uses any more, with their sizes."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--database-url")
    args = parser.parse_args()
    with ConnectionPool(database_url(args.database_url), min_size=1, max_size=2) as pool:
        with pool.connection() as connection:
            users = connection.execute("SELECT id, tailscale_login FROM users ORDER BY tailscale_login").fetchall()
        for user_id, login in users:
            scope = UserScope(pool, user_id)
            references = References(PostgresDataStore(scope), AssetStore(scope))
            rows = [(key, references.size(key)) for key in references.orphans()]
            rows += [(asset.logical_path, asset.size_bytes) for asset in references.orphan_uploads()]
            rows += [(f"{SANDBOX}/{chat_id}", references.sandbox_size(chat_id)) for chat_id in references.orphan_sandbox_chats()]
            print(f"{login}: {len(rows)} unused, {_megabytes(sum(size for _, size in rows))}")
            for key, size in rows:
                print(f"  {_megabytes(size):>12}  {key}")


if __name__ == "__main__":
    main()
