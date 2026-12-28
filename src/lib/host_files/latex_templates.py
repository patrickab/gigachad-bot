"""LaTeX template sets in `templates/latex`: Beamer presentations with ready-made slides, and plain documents such as letters.

A set is a folder with a `skeleton.tex` and a `template.toml`: `label`, `files` a new document gets, and optionally `image_macro`
and the `[[groups]]` of its slides, in order. One with a folder `primitives/` is a presentation set.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path
import re
import shutil
import tomllib

import config
from lib.host_files.tex_source import plain_lines

TEMPLATE_SETS = config.TEMPLATES / "latex"
IMAGE_DIRECTORY = "imgs"
_MANIFEST = "template.toml"
_THEME = re.compile(r"\\usetheme\s*(?:\[[^\]]*\])?\s*\{(?P<name>[^}]*)\}")
_PRIMITIVE_FILE = re.compile(r"^(?P<number>\d+)-(?P<name>[^.]+)\.tex$")
_PRIMITIVE_HEADER = re.compile(r"^%\s*(?P<label>[^:]*?\S)\s*:\s*(?P<description>\S.*?)\s*$")
_MACRO = re.compile(r"[A-Za-z]+")
_COMMAND_WITH_ARGUMENT = re.compile(r"\\[a-zA-Z]+\{([^}]*)\}")
_COMMAND = re.compile(r"\\[a-zA-Z]+")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LatexPrimitive:
    """A ready-made slide of a template set, *text* is its LaTeX and *preview* the version of its preview PNG, if it has one."""

    id: str
    group: str
    group_label: str
    label: str
    description: str
    summary: str
    text: str
    preview: int | None = None


@dataclass(frozen=True)
class PrimitiveGroup:
    """The slides in the folder `primitives/<key>`, shown as *label*."""

    key: str
    label: str


@dataclass(frozen=True)
class _Slides:
    """The slides read from files of these *versions*, with the file of each slide by its id."""

    versions: tuple[tuple[Path, int | None, int | None], ...]
    primitives: list[LatexPrimitive]
    sources: dict[str, Path]


class TemplateSet:
    """One template set: what a new document starts from and, for a presentation set, its slides."""

    def __init__(
        self, path: Path, label: str, files: tuple[str, ...], image_macro: str | None, groups: tuple[PrimitiveGroup, ...]
    ) -> None:
        self.name = path.name
        self.label = label
        self.path = path
        self.files = files
        self.groups = groups
        self._image_macro = image_macro
        self._read: _Slides | None = None

    @property
    def is_presentation(self) -> bool:
        return (self.path / "primitives").is_dir()

    def primitives(self) -> list[LatexPrimitive]:
        r"""The slides by group, unknown groups last, then by number. A malformed file is logged and skipped.

        A slide is a file `primitives/<group>/<NN>-<name>.tex`: a header line `% <Label>: <description>`, then one
        `\begin{frame}...\end{frame}`.
        """
        return self._slides().primitives

    def source(self, primitive_id: str) -> Path | None:
        return self._slides().sources.get(primitive_id)

    def preview(self, primitive_id: str) -> Path | None:
        source = self.source(primitive_id)
        if source is None:
            return None
        preview = preview_path(source)
        return preview if preview.is_file() else None

    def image_reference(self, image: str) -> str | None:
        """The LaTeX that shows the file *image* with this set's image macro, None for a set without one."""
        return None if self._image_macro is None else rf"\{self._image_macro}{{{image}}}"

    def populate(self, folder: Path) -> None:
        """Start a document in *folder*: `main.tex`, the set's files and an empty `imgs/`. FileExistsError when it has a `main.tex`."""
        skeleton = (self.path / "skeleton.tex").read_bytes()
        with (folder / "main.tex").open("xb") as file:
            file.write(skeleton)
        for name in self.files:
            shutil.copyfile(self.path / name, folder / name)
        (folder / IMAGE_DIRECTORY).mkdir()

    def _slides(self) -> _Slides:
        versions = tuple(
            (path, _mtime_ns(path), _mtime_ns(preview_path(path))) for path in sorted(self.path.glob("primitives/*/*.tex"))
        )
        read = self._read
        if read is None or read.versions != versions:
            read = self._read_slides(versions)
            self._read = read
        return read

    def _read_slides(self, versions: tuple[tuple[Path, int | None, int | None], ...]) -> _Slides:
        labels = {group.key: group.label for group in self.groups}
        order = list(labels)
        ranked: list[tuple[tuple[int, str], int, str, LatexPrimitive, Path]] = []
        for path, _, _ in versions:
            read = _read_primitive(path, labels)
            if read is None:
                log.warning("Skipping malformed LaTeX primitive %s", path)
                continue
            number, primitive = read
            rank = (order.index(primitive.group), "") if primitive.group in labels else (len(order), primitive.group)
            ranked.append((rank, number, primitive.id, primitive, path))
        ranked.sort(key=lambda entry: entry[:3])
        return _Slides(versions, [entry[3] for entry in ranked], {entry[2]: entry[4] for entry in ranked})


def template_sets() -> list[TemplateSet]:
    """The template sets by name. One with a malformed `template.toml` is logged and skipped."""
    if not TEMPLATE_SETS.is_dir():
        return []
    found = []
    for folder in sorted(TEMPLATE_SETS.iterdir()):
        manifest = folder / _MANIFEST
        if (folder / "skeleton.tex").is_file() and (version := _mtime_ns(manifest)) is not None:
            template = _load_set(folder, version)
            if template is not None:
                found.append(template)
    return found


def template_set(name: str) -> TemplateSet | None:
    return next((template for template in template_sets() if template.name == name), None)


def presentation_theme(root: Path) -> TemplateSet | None:
    """The presentation set whose theme the root document *root* uses."""
    try:
        text = root.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    code = "".join(plain_lines(text))
    sets = {template.name: template for template in template_sets() if template.is_presentation}
    return next((sets[name] for match in _THEME.finditer(code) if (name := match.group("name").strip()) in sets), None)


def preview_path(path: Path) -> Path:
    """Where the preview PNG of the slide file *path* lies, whether or not it exists."""
    return path.parents[2] / "previews" / path.parent.name / f"{path.stem}.png"


def _summary(description: str) -> str:
    r"""The first clause of *description* as plain text: `\cmd{x}` reads as `x`, other commands drop."""
    clause = _COMMAND.sub("", _COMMAND_WITH_ARGUMENT.sub(r"\1", description.split(", ")[0]))
    clause = " ".join(clause.split())
    return clause[:1].upper() + clause[1:]


@lru_cache(maxsize=32)
def _load_set(folder: Path, _version: int) -> TemplateSet | None:
    """The template set in *folder*, None when its `template.toml` is malformed. *_version*, that file's mtime, keys the cache."""
    try:
        manifest = tomllib.loads((folder / _MANIFEST).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        manifest = None
    if manifest is None or not _is_valid_manifest(folder, manifest):
        log.warning("Skipping LaTeX template set %s with a malformed %s", folder, _MANIFEST)
        return None
    groups = tuple(PrimitiveGroup(group["key"], group["label"]) for group in manifest.get("groups", []))
    return TemplateSet(folder, manifest["label"], tuple(manifest.get("files", [])), manifest.get("image_macro"), groups)


def _is_valid_manifest(folder: Path, manifest: dict) -> bool:
    files, macro, groups = manifest.get("files", []), manifest.get("image_macro"), manifest.get("groups", [])
    names_own_files = isinstance(files, list) and all(
        isinstance(name, str) and Path(name).name == name and (folder / name).is_file() for name in files
    )
    valid_macro = macro is None or (isinstance(macro, str) and _MACRO.fullmatch(macro) is not None)
    valid_groups = isinstance(groups, list) and all(
        isinstance(group, dict) and isinstance(group.get("key"), str) and isinstance(group.get("label"), str) for group in groups
    )
    return isinstance(manifest.get("label"), str) and names_own_files and valid_macro and valid_groups


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _read_primitive(path: Path, group_labels: dict[str, str]) -> tuple[int, LatexPrimitive] | None:
    """The number and the slide of the file *path*, None when its name, header or frame is malformed."""
    named = _PRIMITIVE_FILE.match(path.name)
    try:
        header, _, body = path.read_text(encoding="utf-8").partition("\n")
    except (OSError, UnicodeDecodeError):
        return None
    described = _PRIMITIVE_HEADER.match(header)
    text = body.strip()
    one_frame = text.startswith(r"\begin{frame}") and text.endswith(r"\end{frame}") and text.count(r"\begin{frame}") == 1
    if named is None or described is None or not one_frame:
        return None
    preview = _mtime_ns(preview_path(path))
    group = path.parent.name
    description = described.group("description")
    return int(named.group("number")), LatexPrimitive(
        id=f"{group}/{named.group('name')}",
        group=group,
        group_label=group_labels.get(group, group[:1].upper() + group[1:]),
        label=described.group("label"),
        description=description,
        summary=_summary(description),
        text=text,
        preview=None if preview is None else preview // 1_000_000,
    )
