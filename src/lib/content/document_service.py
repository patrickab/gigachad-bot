"""Creates, writes, moves and renames the documents of projects and notes, keeping every reference to them in step."""

from dataclasses import dataclass
import logging
from pathlib import Path, PurePosixPath
from typing import Callable

import config
from lib.content import workbench
from lib.content.attachment_materialize import cached_markdown, sync_library_pdf
from lib.content.project_store import ProjectStore
from lib.content.references import References, Released, is_project_document
from lib.foundation.text_merge import text_over
from lib.host_files import latex, latex_references
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import (
    ABSENT,
    DataStore,
    InvalidStorageKey,
    StorageNotFoundError,
    read_text,
    retry_on_conflict,
    validate_key,
    write_text,
)
from lib.storage.storage_namespace import (
    GRAPH,
    NOTE,
    PDFS,
    library_pdf,
    pdf_stem,
    project_attachment_prefix,
    project_document,
    project_document_prefix,
)

logger = logging.getLogger(__name__)

# `(old, new)`, each a storage key or disk path: `PostgresKeyRelocator.relocate`.
Relocate = Callable[[str, str], None]


class DocumentNotFound(Exception):
    """The document is unknown, outside the scope it was named in, or not stored."""


class DocumentNameConflict(Exception):
    """Another document already has the destination name."""


class ProjectNotFound(Exception):
    """A project scope names a project the catalog does not have."""


class InvalidDocumentName(ValueError):
    """A rename target without a usable file name."""


def under(key: str, prefix: str) -> bool:
    """Whether *key* is *prefix* itself or lies below it."""
    return key == prefix or key.startswith(f"{prefix}/")


@dataclass(frozen=True)
class DocumentScope:
    """The notes (empty slug) or the documents of one project."""

    slug: str

    @property
    def prefix(self) -> str:
        return project_document_prefix(self.slug) if self.slug else NOTE

    def key_for(self, name: str) -> str:
        return f"{self.prefix}/{name}"

    def require(self, store: ProjectStore) -> None:
        """Raise ProjectNotFound when the project is unknown."""
        if self.slug:
            try:
                store.require(self.slug)
            except FileNotFoundError as exc:
                raise ProjectNotFound("Project not found") from exc

    def owns(self, store: ProjectStore, key: str) -> bool:
        """Whether *key* is a note, or a file the project references. ProjectNotFound when the project is unknown."""
        if not self.slug:
            return under(key, NOTE)
        try:
            return key in set(store.list_files(self.slug))
        except FileNotFoundError as exc:
            raise ProjectNotFound(str(exc)) from exc

    def link(self, store: ProjectStore, key: str, name: str | None = None, extraction_of: str | None = None) -> None:
        """Reference *key* from the project, if this is one, marked as made from the PDF *extraction_of* when given."""
        if self.slug:
            store.add_file(self.slug, key, extraction_of)
            if name is not None:
                store.set_file_name(self.slug, key, name)

    def unlink(self, store: ProjectStore, key: str) -> None:
        if self.slug:
            store.remove_file(self.slug, key)

    def shown_name(self, store: ProjectStore, key: str) -> str:
        if self.slug:
            return dict(store.list_named_files(self.slug)).get(key, PurePosixPath(key).name)
        return PurePosixPath(key).name

    def removal(self, path: str) -> Released:
        """What removing *path* from here releases: a note outright, a project file once nothing else references it."""
        if self.slug:
            return Released(refs={path})
        try:
            key = validate_key(path)
        except ValueError:
            return Released()
        return Released(owned={key}) if under(key, NOTE) else Released()


def is_known(store: ProjectStore, key: str) -> bool:
    """Whether *key* is a library PDF, an architecture source or referenced by any project."""
    return under(key, PDFS) or under(key, GRAPH) or key in set(store.list_all_files())


def is_stored(docs: DataStore, assets: AssetStore, key: str) -> bool:
    """Whether *key* holds a document or an asset."""
    return docs.is_file(key) or bool(assets.list(key))


def create(store: ProjectStore, docs: DataStore, scope: DocumentScope, name: str, content: bytes) -> str:
    """Store the new document *name* in *scope*, returning its key. All or nothing.

    DocumentNameConflict when a document of that name is stored, listed or not, or a project file is shown under it.
    """
    scope.require(store)
    key = project_document(scope.slug, name) if scope.slug else scope.key_for(name)
    if is_name_taken(store, scope, key, name):
        raise DocumentNameConflict(key)
    try:
        docs.create_bytes(key, content)
    except FileExistsError as exc:
        raise DocumentNameConflict(key) from exc
    try:
        scope.link(store, key)
    except Exception:
        docs.delete(key)
        raise
    return key


def _write_over(docs: DataStore, key: str, content: str, base: str) -> str:
    """Merge *content*, made from *base*, into what *key* holds and return the stored text.

    StorageConflictError when others keep writing in between.
    """
    def merge_and_write() -> str:
        try:
            current, revision = read_text(docs, key)
        except StorageNotFoundError:
            current, revision = None, ABSENT
        stored = text_over(key, content, base, current)
        write_text(docs, key, stored, expected=revision)
        return stored

    return retry_on_conflict(merge_and_write, f"{key} changed on another device; reload before saving")


def write(
    store: ProjectStore, docs: DataStore, assets: AssetStore, scope: DocumentScope, name: str, content: str, base: str | None = None,
) -> tuple[str, str]:
    """Create or overwrite the text document *name* in *scope*, returning its key and the stored text.

    - With *base*, the text *content* was made from, changes the document got since are merged in (`text_over`)
    - A new document is listed in its project
    - A stored one is listed nowhere anew, and its project may be gone: another project can still list it
    - Copies of a project document attached to the project's chats are refreshed
    """
    key = project_document(scope.slug, name) if scope.slug else scope.key_for(name)
    if not docs.is_file(key):
        scope.require(store)
        # Before the write: if listing failed after it, no later save would list the document
        scope.link(store, key)
    if base is None:
        write_text(docs, key, content)
    else:
        content = _write_over(docs, key, content, base)
    if not scope.slug:
        return key, content
    encoded = content.encode("utf-8")
    for asset in assets.list(project_attachment_prefix(scope.slug), kind="upload"):
        if PurePosixPath(asset.logical_path).name == name:
            assets.write("upload", asset.logical_path, encoded)
    return key, content


def add_extraction(store: ProjectStore, docs: DataStore, slug: str, pdf: str, markdown: str) -> None:
    """Add the *markdown* extracted from the PDF at *pdf* to the project as `<stem>.md`, marked as its extraction.

    - A document already stored under that name is kept, and not marked
    - Not marked either when the project no longer lists *pdf*
    """
    key = project_document(slug, f"{pdf_stem(PurePosixPath(pdf).name)}.md")
    is_new = not docs.exists(key)
    if is_new:
        write_text(docs, key, markdown)
    is_marked = is_new and pdf in store.list_files(slug)
    store.add_file(slug, key, extraction_of=pdf if is_marked else None)


def extractions(store: ProjectStore, docs: DataStore, assets: AssetStore, slug: str) -> dict[str, str]:
    """The PDF each extraction listed in project *slug* was made from, by the Markdown's path.

    An unmarked `<stem>.md` of a listed PDF counts too while its text is what was extracted from that PDF.
    """
    files = store.list_files(slug)
    marked = store.extraction_marks(slug)
    unmarked = set(files) - set(marked)
    found = {}
    for pdf in files:
        if not pdf.lower().endswith(".pdf"):
            continue
        name = PurePosixPath(pdf).name
        stem = pdf_stem(name)
        # Where extractions are stored, and where opening one in the workbench moves it.
        places = (
            f"{project_document_prefix(slug)}/{stem}.md",
            str(workbench.kind_directory(config.WORKBENCH, "markdown") / slug / stem / f"{stem}.md"),
        )
        candidates = [path for path in places if path in unmarked]
        if not candidates:
            continue
        library = cached_markdown(assets, name)
        if library is None:
            continue
        found.update({path: pdf for path in candidates if _content(docs, path) == library.encode()})
    return {**found, **marked}


def _content(docs: DataStore, path: str) -> bytes | None:
    if Path(path).is_absolute():
        return Path(path).read_bytes() if Path(path).is_file() else None
    return docs.read_bytes(path)[0] if docs.is_file(path) else None


def move(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, source: DocumentScope, target: DocumentScope) -> str:
    """Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key.

    Whatever references *key* follows. DocumentNameConflict when *target* has a document of that name.
    """
    if not source.owns(store, key) or not docs.is_file(key):
        raise DocumentNotFound(key)
    target.require(store)
    shown = source.shown_name(store, key)
    destination = target.key_for(PurePosixPath(key).name if target.slug else shown)
    if destination != key:
        if docs.exists(destination):
            raise DocumentNameConflict(destination)
        relocate(key, destination)
    extraction_of = store.extraction_marks(source.slug).get(destination) if source.slug else None
    source.unlink(store, destination)
    target.link(store, destination, shown, extraction_of)
    return destination


def renamed(file_name: str, name: str) -> str:
    """*name* with the suffixes of *file_name* added, unless it ends in the last of them.

    InvalidDocumentName for an empty name, a path separator or a control character.
    """
    name = name.strip()
    if not name:
        raise InvalidDocumentName("Document name is required")
    if "/" in name or "\\" in name or name in {".", ".."} or any(ord(character) < 32 for character in name):
        raise InvalidDocumentName("A file name cannot hold a path separator")
    suffix = Path(file_name).suffix
    if suffix and not name.lower().endswith(suffix.lower()):
        name += "".join(Path(file_name).suffixes)
    return name


def is_name_taken(store: ProjectStore, scope: DocumentScope, path: str, name: str) -> bool:
    """Whether another file of *scope*'s project is shown as *name*, ignoring case."""
    if not scope.slug:
        return False
    return any(other != path and shown.lower() == name.lower() for other, shown in store.list_named_files(scope.slug))


def rename(store: ProjectStore, docs: DataStore, relocate: Relocate, scope: DocumentScope, key: str, name: str) -> tuple[str, str]:
    """Rename the stored document *key* of *scope* to `renamed(..., name)`, returning its new key and file name.

    - Whatever references the key follows, and every project shows the document under its new file name
    - DocumentNameConflict for a taken name, InvalidDocumentName for anything but a note or project document
    """
    if not scope.owns(store, key):
        raise DocumentNotFound(key)
    if not (under(key, NOTE) or is_project_document(key)):
        raise InvalidDocumentName("This file cannot be renamed")
    if not docs.is_file(key):
        raise DocumentNotFound(key)
    destination = str(PurePosixPath(key).with_name(renamed(PurePosixPath(key).name, name)))
    try:
        validate_key(destination)
    except InvalidStorageKey as exc:
        raise InvalidDocumentName("Invalid file name") from exc
    if destination != key:
        if docs.exists(destination) or is_name_taken(store, scope, key, PurePosixPath(destination).name):
            raise DocumentNameConflict(destination)
        relocate(key, destination)
    store.forget_file_names(destination)
    return destination, PurePosixPath(destination).name


def rename_on_disk(
    store: ProjectStore, relocate: Relocate, roots: FileRoots, files: DiskFiles, scope: DocumentScope, path: str, name: str,
) -> tuple[Path, list[Path]]:
    """Rename the file at the absolute *path* to `renamed(..., name)`, returning its new path and the other files rewritten for it.

    - Whatever references the path follows, else the file keeps its old name. DocumentNameConflict for a taken name
    - Refused where *roots* refuses saving, DocumentNotFound for a file the project of *scope* does not reference
    - The rewritten files are the `.tex` and `.bib` files of the same LaTeX project. A failure there leaves the rename in place
    """
    scope.require(store)
    if scope.slug and path not in set(store.list_files(scope.slug)):
        raise DocumentNotFound(path)
    source = Path(path)
    target = source.with_name(renamed(source.name, name))
    if target == source:
        return source, []
    if is_name_taken(store, scope, path, target.name):
        raise DocumentNameConflict(str(target))
    try:
        roots.rename(path, target.name)
    except FileExistsError as exc:
        raise DocumentNameConflict(str(target)) from exc
    try:
        relocate(path, str(target))
    except BaseException:
        target.rename(source)
        raise
    store.forget_file_names(str(target))
    if source.suffix == ".tex":
        latex.discard_build(source)
        latex.discard_build(target)
    return target, _follow_in_tex_project(roots, files, source, target)


def _follow_in_tex_project(roots: FileRoots, files: DiskFiles, source: Path, target: Path) -> list[Path]:
    """Rewrite the references to the renamed *source* in the LaTeX project holding *target*, returning the files rewritten.

    A failure is logged, not raised.
    """
    try:
        project = latex.project_of(target, ceiling=roots.ceiling_of(target))
        if project.root is not None:
            folder = project.folder
        elif project.candidates:
            folder = project.candidates[0].parent
        else:
            return []
        rewritten = latex_references.rewrite_references(folder, source, target)
    except Exception:
        logger.exception("Could not repoint the references to %s", target)
        return []
    for path in rewritten:
        try:
            files.record(path)
        except Exception:
            logger.exception("Could not record the change to %s", path)
    return rewritten


def follow_library_pdf(assets: AssetStore, references: References, old_name: str, new_name: str, content: Callable[[], bytes]) -> None:
    """Move the library copy of a renamed PDF to its new name. The old copy stays while something else uses it."""
    if old_name == new_name or not new_name.lower().endswith(".pdf") or assets.stat(library_pdf(old_name)) is None:
        return
    sync_library_pdf(assets, new_name, content())
    references.release(Released(refs={library_pdf(old_name)}))


def file_name(store: ProjectStore, docs: DataStore, key: str) -> str:
    """The file name the stored project document *key* takes on disk: the name it is shown under.

    DocumentNotFound for a canvas, which cannot leave the app, and for anything else that is no such document.
    """
    names = dict(store.list_all_named_files())
    if key not in names or not is_project_document(key) or key.endswith(".canvas") or not docs.is_file(key):
        raise DocumentNotFound(key)
    return Path(names[key]).name


def move_to_folder(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, folder: Path) -> Path:
    """Move the stored project document *key* into *folder* on disk under its shown name, returning the new file.

    Whatever references the document follows. DocumentNameConflict when *folder* has a file of that name.
    """
    target = folder / file_name(store, docs, key)
    content, _ = docs.read_bytes(key)
    try:
        with target.open("xb") as file:
            file.write(content)
    except FileExistsError as exc:
        raise DocumentNameConflict(str(target)) from exc
    try:
        relocate(key, str(target))
    except Exception:
        target.unlink()
        raise
    return target
