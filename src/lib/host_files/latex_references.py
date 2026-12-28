"""Repoints the references a LaTeX project holds to a file that was renamed."""

from functools import partial
import io
import logging
import os
from pathlib import Path
import re

from lib.host_files import latex
from lib.host_files.disk_files import rewrite_text

logger = logging.getLogger(__name__)

_SOURCE_SUFFIXES = {".tex", ".bib"}
_SKIPPED_FOLDERS = {"node_modules"}
_GRAPHICS = (".pdf", ".png", ".jpg", ".jpeg", ".eps")
_REFERENCED_SUFFIXES = {*_SOURCE_SUFFIXES, *_GRAPHICS}
_IMPLIED_SUFFIXES = {
    "includegraphics": _GRAPHICS,
    "input": (".tex",),
    "include": (".tex",),
    "includeonly": (".tex",),
    "bibliography": (".bib",),
    "addbibresource": (),
}
_LISTS = {"includeonly", "bibliography"}
_COMMAND = re.compile(
    r"(?P<head>\\(?P<name>includegraphics|includeonly|include|input|bibliography|addbibresource)\*?(?![A-Za-z])"
    r"\s*(?:\[[^\]]*\]\s*)?\{)(?P<args>[^{}]*)(?=\})"
)
_PADDED = re.compile(r"(\s*)(.*?)(\s*)", re.DOTALL)


def rewrite_references(folder: Path, renamed_from: Path, renamed_to: Path) -> list[Path]:
    """Repoint the references in the `.tex` and `.bib` files under *folder*, returning the files it rewrote.

    - A reference keeps its form, without an extension or with `./`, as long as it still finds the renamed file
    - Commented-out references stay, `% !TEX root` lines are repointed
    - A file that cannot be read, decoded or written is logged and skipped
    - Blocks while a save of one of these files runs, so never call it on the event loop
    """
    source = Path(os.path.normpath(renamed_from))
    target = Path(os.path.normpath(renamed_to))
    if source.suffix.lower() not in _REFERENCED_SUFFIXES:
        return []
    rewritten = []
    for file in _source_files(folder):
        try:
            is_mentioning_source = source.stem in file.read_bytes().decode("utf-8")
            follow_rename = partial(_rewritten, file=file, folder=folder, source=source, target=target)
            if is_mentioning_source and rewrite_text(file, follow_rename):
                rewritten.append(file)
        except (OSError, UnicodeDecodeError) as error:
            logger.warning("Skipped the references in %s: %s", file, error)
    return rewritten


def _source_files(folder: Path) -> list[Path]:
    found = []
    for directory, subfolders, names in os.walk(folder):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith(".") and name not in _SKIPPED_FOLDERS)
        found += [
            path for name in sorted(names)
            if (path := Path(directory, name)).suffix.lower() in _SOURCE_SUFFIXES and not latex.is_build_output(path)
        ]
    return found


def _rewritten(text: str, file: Path, folder: Path, source: Path, target: Path) -> str:
    lines = []
    for number, line in enumerate(io.StringIO(text, newline="")):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        if number < latex.MAGIC_COMMENT_LINES and (root := latex.ROOT_COMMENT.match(body)):
            # Relative to the file's own folder, unlike the commands
            body = root["head"] + _followed(root["root"], file.parent, (), source, target) + root["tail"]
        else:
            comment = latex.COMMENT.search(body)
            cut = comment.start() if comment else len(body)
            body = _COMMAND.sub(lambda command: _command_followed(command, folder, source, target), body[:cut]) + body[cut:]
        lines.append(body + ending)
    return "".join(lines)


def _command_followed(command: re.Match[str], folder: Path, source: Path, target: Path) -> str:
    name = command["name"]
    references = command["args"].split(",") if name in _LISTS else [command["args"]]
    implied = _IMPLIED_SUFFIXES[name]
    return command["head"] + ",".join(_followed(reference, folder, implied, source, target) for reference in references)


def _followed(reference: str, base: Path, implied: tuple[str, ...], source: Path, target: Path) -> str:
    """*reference*, relative to *base*, pointing at *target* when it points at *source*, else unchanged."""
    leading, path, trailing = _PADDED.fullmatch(reference).groups()
    resolved = os.path.normpath(base / path)
    followed = Path(os.path.relpath(target, base)).as_posix()
    if resolved != str(source):
        if not _implies(resolved, implied, source):
            return reference
        if source.suffix.lower() != target.suffix.lower():
            return reference
        bare = followed.removesuffix(target.suffix)
        if _implies(os.path.normpath(base / bare), implied, target):
            followed = bare
    if path.startswith("./") and not followed.startswith("../"):
        followed = f"./{followed}"
    return leading + followed + trailing


def _implies(resolved: str, implied: tuple[str, ...], source: Path) -> bool:
    """Whether TeX finds *source* for *resolved*, trying the *implied* suffixes in order."""
    for suffix in implied:
        if resolved + suffix == str(source):
            return True
        if Path(resolved + suffix).is_file():
            return False
    return False
