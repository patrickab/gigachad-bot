"""LaTeX builds with `latexmk`, and tex projects: which root document a file belongs to and small edits of its sources."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import time
from typing import TYPE_CHECKING
import zlib

from lib.foundation.file_lock import async_file_lock
from lib.foundation.process_owner import owned_environment, user_program_environment
from lib.host_files.disk_files import rewrite_text
from lib.host_files.tex_source import COMMENT, plain_lines

if TYPE_CHECKING:
    from collections.abc import Callable

BUILD_DIRECTORY = ".latex-build"
_AUX_SUFFIXES = (
    ".aux", ".log", ".synctex.gz", ".fls", ".fdb_latexmk", ".out", ".toc", ".bbl", ".blg", ".bcf", ".run.xml",
)
# A first section, an empty body builds no PDF ("No pages of output")
NEW_DOCUMENT = """\
\\documentclass[11pt]{article}
\\usepackage{graphicx}

\\begin{document}

\\section{Introduction}

\\end{document}
"""

_BUILD_TIMEOUT_SECONDS = 120
_LOG_TAIL_LINES = 40
_PUBLISHED_HASH_LENGTH = 16
_PDF_STREAM_START = re.compile(rb"stream\r?\n")
_PDF_STREAM_END = b"endstream"
# What names the moment of a build: the Info dictionary's dates, the trailer's /ID and the same in XMP metadata
_PDF_BUILD_TIME = re.compile(
    rb"/(?:CreationDate|ModDate)\s*\([^)]*\)|/ID\s*\[[^\]]*\]"
    rb"|<(xmp:CreateDate|xmp:ModifyDate|xmp:MetadataDate|dc:date|xmpMM:DocumentID|xmpMM:InstanceID)>.*?</\1>",
    re.DOTALL,
)
_PDF_OFFSETS = re.compile(rb"/Length\s+\d+|startxref\s+\d+|\b\d{10} \d{5} [nf]")
# Builds of the same pages differ by a few bytes, as their dates compress differently
_BUILD_TIME_SIZE_DIFFERENCE = 1024
_KEPT_PUBLISHED_COPIES = 3
MAGIC_COMMENT_LINES = 5
_ANCESTOR_LEVELS = 2
ROOT_COMMENT = re.compile(r"^(?P<head>\s*%\s*!TEX\s+root\s*=\s*)(?P<root>\S.*?)(?P<tail>\s*)$", re.IGNORECASE)
_PACKAGE_LOAD = re.compile(r"\\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{(?P<names>[^}]*)\}")
_ENGINE_FLAGS = {"pdflatex": "-pdf", "xelatex": "-pdfxe", "lualatex": "-pdflua"}
_ENGINE_COMMENT = re.compile(r"^\s*%\s*!TEX\s+program\s*=\s*(\w+)", re.IGNORECASE)
_FILE_LINE_ERROR = re.compile(r"^(?P<file>[^\s:][^:\n]*\.\w+):(?P<line>\d+): (?P<message>.+)$")
_BARE_ERROR = re.compile(r"^! (?P<message>.+)$")
_ERROR_LINE = re.compile(r"^l\.(?P<line>\d+)\b")
_BARE_ERROR_LOOKAHEAD = 10

log = logging.getLogger(__name__)


class LatexUnavailable(RuntimeError):
    """`latexmk` is not installed."""


@dataclass(frozen=True)
class LatexIssue:
    """One TeX error, with the line and file as far as the log names them."""

    line: int | None
    message: str
    file: str | None


@dataclass(frozen=True)
class TexProject:
    """A tex project, with the root documents to choose from when its root is unknown."""

    folder: Path
    root: Path | None
    candidates: list[Path]


@dataclass(frozen=True)
class LatexBuild:
    """Outcome of one build. A failed one still names the PDF of the last successful build, if there is one."""

    ok: bool
    pdf_path: str | None
    errors: list[LatexIssue]
    log_tail: str
    duration_ms: int


def is_latexmk_installed() -> bool:
    return shutil.which("latexmk") is not None


def engine_flag(source: str) -> str:
    """The latexmk flag for the engine a `% !TEX program` comment at the top of *source* names, else for pdflatex."""
    for line in source.splitlines()[:MAGIC_COMMENT_LINES]:
        if match := _ENGINE_COMMENT.match(line):
            return _ENGINE_FLAGS.get(match.group(1).lower(), "-pdf")
    return "-pdf"


def parse_errors(output: str, source: Path) -> list[LatexIssue]:
    """The distinct TeX errors in the *output* of latexmk or TeX for *source*.

    An error outside the folder of *source*, as in a package, names its file and line in the message only.
    """
    lines = output.splitlines()
    errors: list[LatexIssue] = []
    for index, text in enumerate(lines):
        if match := _FILE_LINE_ERROR.match(text):
            issue = _issue_in(match["file"], int(match["line"]), match["message"], source)
        elif match := _BARE_ERROR.match(text):
            issue = LatexIssue(_context_line(lines[index + 1 : index + 1 + _BARE_ERROR_LOOKAHEAD]), match["message"], None)
        else:
            continue
        if issue not in errors:
            errors.append(issue)
    return errors


def _issue_in(file: str, line: int, message: str, source: Path) -> LatexIssue:
    path = Path(os.path.normpath(source.parent / file))
    if path.is_relative_to(source.parent):
        return LatexIssue(line, message, str(path))
    return LatexIssue(None, f"{path.name}:{line}: {message}", None)


def _context_line(following: list[str]) -> int | None:
    for text in following:
        if match := _ERROR_LINE.match(text):
            return int(match["line"])
    return None


def _tail(output: str) -> str:
    return "\n".join(output.splitlines()[-_LOG_TAIL_LINES:])


def _command(source: Path, output_directory: Path, engine: str) -> list[str]:
    return [
        "latexmk",
        "-norc",  # latexmk runs an rc file as Perl: a cloned repository's could run code and enable shell escape
        engine,
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        "-synctex=1",
        f"-outdir={output_directory}",
        source.name,
    ]


def _kill_group(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


async def _run_latexmk(command: list[str], directory: Path) -> tuple[int | None, str]:
    """The exit code of *command*, None when it was stopped at the time limit, and its output."""
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=directory,
        # TeX wraps log lines at 79 characters, cutting error messages
        env=owned_environment({**user_program_environment(), "max_print_line": "10000"}),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,  # latexmk spawns the TeX engine, a timeout must stop the whole group
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), _BUILD_TIMEOUT_SECONDS)
    except TimeoutError:
        _kill_group(process)
        output, _ = await process.communicate()
        return None, output.decode("utf-8", errors="replace")
    except asyncio.CancelledError:
        _kill_group(process)
        raise
    return process.returncode, output.decode("utf-8", errors="replace")


def _modification_time(path: Path) -> int | None:
    return path.stat().st_mtime_ns if path.is_file() else None


async def _compile(source: Path, output_directory: Path, engine: str) -> tuple[int | None, str]:
    log_path = output_directory / f"{source.stem}.log"
    previous_log_time = _modification_time(log_path)
    command = _command(source, output_directory, engine)
    code, output = await _run_latexmk(command, source.parent)
    is_failure = code not in (0, None)
    if is_failure and _modification_time(log_path) == previous_log_time:
        # latexmk repeated a cached failure without running TeX, which `-g` forces: its cause may be gone
        program, *arguments = command
        return await _run_latexmk([program, "-g", *arguments], source.parent)
    return code, output


async def build(source: Path) -> LatexBuild:
    """Compile *source* after any build of it that already runs. TeX errors and a timeout are part of the result."""
    if not is_latexmk_installed():
        raise LatexUnavailable("latexmk is not installed on the server, install a TeX distribution such as TeX Live")
    async with async_file_lock(f"latex-build:{source}"):
        started = time.monotonic()
        output_directory = source.parent / BUILD_DIRECTORY
        engine = engine_flag(await asyncio.to_thread(_read_head, source))
        code, output = await _compile(source, output_directory, engine)
        if code == 0:
            await asyncio.to_thread(_publish, output_directory / f"{source.stem}.pdf")
        published = await asyncio.to_thread(_published_copies, output_directory / f"{source.stem}.pdf")
        duration_ms = round((time.monotonic() - started) * 1000)
    if code is None:
        errors = [LatexIssue(None, f"The build was stopped after {_BUILD_TIMEOUT_SECONDS} seconds", None)]
    else:
        log = output_directory / f"{source.stem}.log"
        errors = [] if code == 0 else (
            parse_errors(await asyncio.to_thread(_read_log, log), source) or parse_errors(output, source)
            or [LatexIssue(None, f"latexmk exited with code {code}", None)]
        )
    return LatexBuild(
        ok=code == 0,
        pdf_path=str(published[0]) if published else None,
        errors=errors,
        log_tail="" if code == 0 else _tail(output),
        duration_ms=duration_ms,
    )


def _published_copies(pdf: Path) -> list[Path]:
    """The published copies of *pdf*, newest first."""
    if not pdf.parent.is_dir():
        return []
    name = re.compile(rf"{re.escape(pdf.stem)}\.[0-9a-f]{{{_PUBLISHED_HASH_LENGTH}}}\.view\.pdf")
    copies = [path for path in pdf.parent.iterdir() if name.fullmatch(path.name)]
    return sorted(copies, key=lambda path: path.stat().st_mtime_ns, reverse=True)


def _digest_without_build_time(pdf: bytes) -> bytes:
    """A digest of *pdf* that two builds of the same pages share."""
    digest = hashlib.sha256()
    end = 0
    while stream := _PDF_STREAM_START.search(pdf, end):
        # `find`, as an expression would step through every byte of a large image while holding the GIL
        stream_end = pdf.find(_PDF_STREAM_END, stream.end())
        if stream_end < 0:
            break
        before = pdf[end:stream.start()]
        end = stream_end + len(_PDF_STREAM_END)
        dictionary = before[before.rfind(b" obj") + 1:]
        # Offsets go too: a compressed date changes the length of its stream
        digest.update(_PDF_OFFSETS.sub(b"", _PDF_BUILD_TIME.sub(b"", before)))
        if re.search(rb"/Type\s*/XRef\b", dictionary):
            continue
        content = pdf[stream.end():stream_end]
        if re.search(rb"/Type\s*/(ObjStm|Metadata)\b", dictionary):
            if b"/FlateDecode" in dictionary:
                with contextlib.suppress(zlib.error):
                    content = zlib.decompressobj().decompress(content)
            content = _PDF_BUILD_TIME.sub(b"", content)
        digest.update(b"stream%d:" % len(content) + content)
    digest.update(_PDF_OFFSETS.sub(b"", _PDF_BUILD_TIME.sub(b"", pdf[end:])))
    return digest.digest()


def _shows_the_same(pdf: Path, published: Path) -> bool:
    """Whether *published* differs from *pdf* at most in when it was built."""
    if abs(pdf.stat().st_size - published.stat().st_size) > _BUILD_TIME_SIZE_DIFFERENCE:
        return False
    return _digest_without_build_time(pdf.read_bytes()) == _digest_without_build_time(published.read_bytes())


def _publish(pdf: Path) -> None:
    """Publish *pdf* as `<stem>.<content hash>.view.pdf`, unless it shows the same as the newest copy, and drop old copies."""
    if not pdf.is_file():
        return
    newest = next(iter(_published_copies(pdf)), None)
    if newest is not None and _shows_the_same(pdf, newest):
        return
    # The viewer reads a PDF by byte ranges, so a published copy must never change and the shown one stays a while
    staging = pdf.with_suffix(".view.tmp")
    shutil.copyfile(pdf, staging)
    with staging.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()[:_PUBLISHED_HASH_LENGTH]
    published = pdf.with_suffix(f".{digest}.view.pdf")
    staging.replace(published)
    for stale in _published_copies(pdf)[_KEPT_PUBLISHED_COPIES:]:
        stale.unlink(missing_ok=True)


def _read_log(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""


def build_output(root: Path, suffix: str) -> Path:
    """Where a build of *root* writes its output with *suffix*, such as `.pdf`."""
    return root.parent / BUILD_DIRECTORY / f"{root.stem}{suffix}"


def discard_build(source: Path) -> None:
    """Delete all build outputs of *source*, without waiting for a running build."""
    outputs = source.parent / BUILD_DIRECTORY
    if not outputs.is_dir():
        return
    # The outputs of `a.b.tex` begin with `a.` too
    longer = [f"{sibling.stem}." for sibling in source.parent.glob("*.tex") if sibling.stem.startswith(f"{source.stem}.")]
    for output in outputs.iterdir():
        if output.is_file() and output.name.startswith(f"{source.stem}.") and not output.name.startswith(tuple(longer)):
            output.unlink()


def is_build_output(path: Path) -> bool:
    """Whether *path* is, or lies in, LaTeX build output."""
    is_in_build_directory = BUILD_DIRECTORY in path.parts
    return is_in_build_directory or is_build_output_name(path.name, lambda name: path.with_name(name).is_file())


def is_build_output_name(name: str, has_sibling_file: Callable[[str], bool]) -> bool:
    """Whether *name* names LaTeX build output in its folder.

    An aux file (`main.aux`) counts only if *has_sibling_file* finds its source (`main.tex`).
    """
    if name == BUILD_DIRECTORY or name.endswith(".view.pdf"):
        return True
    suffix = next((suffix for suffix in _AUX_SUFFIXES if name.endswith(suffix)), None)
    return suffix is not None and has_sibling_file(f"{name.removesuffix(suffix)}.tex")


def _read_head(source: Path) -> str:
    with source.open(encoding="utf-8", errors="replace") as file:
        return "".join(file.readline() for _ in range(MAGIC_COMMENT_LINES))


def ensure_package(root: Path, package: str) -> bool:
    """Load *package* in the preamble of *root* unless *root* itself loads it already, returning whether it wrote.

    A root that cannot be read, decoded or written stays as it is.
    """
    try:
        return rewrite_text(root, lambda text: _with_package(text, package))
    except (OSError, UnicodeDecodeError):
        return False


def _with_package(text: str, package: str) -> str:
    lines = text.splitlines(keepends=True)
    plain = plain_lines(lines)
    code = "".join(plain)
    for loaded in _PACKAGE_LOAD.finditer(code):
        if package in (name.strip() for name in loaded.group("names").split(",")):
            return text
    begun = next((index for index, line in enumerate(plain) if r"\begin{document}" in line), None)
    if begun is None:
        return text
    newline = "\r\n" if "\r\n" in text else "\n"
    lines.insert(begun, f"\\usepackage{{{package}}}{newline}")
    return "".join(lines)


def is_root_document(path: Path) -> bool:
    r"""Whether *path* has a `\documentclass` before any `\begin{document}`, comments ignored."""
    try:
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                code = COMMENT.sub("", line)
                declared, begun = code.find(r"\documentclass"), code.find(r"\begin{document}")
                if declared >= 0 and (begun < 0 or declared < begun):
                    return True
                if begun >= 0:
                    return False
    except OSError:
        pass
    return False


def _roots_in(folder: Path) -> list[Path]:
    return [
        path for path in sorted(folder.glob("*.tex")) if not path.name.startswith(".") and path.is_file() and is_root_document(path)
    ]


def holds_root_document(folder: Path) -> bool:
    return bool(_roots_in(folder))


def _default_root(folder: Path) -> Path | None:
    """`main.tex` of *folder*, else its only root document."""
    main = folder / "main.tex"
    if main.is_file():
        return main
    roots = _roots_in(folder)
    return roots[0] if len(roots) == 1 else None


def _magic_root(path: Path, ceiling: Path) -> Path | None:
    """The root a `% !TEX root` comment at the top of *path* names, None when it is missing or outside *ceiling*."""
    try:
        head = _read_head(path)
    except OSError:
        return None
    for line in head.splitlines():
        if match := ROOT_COMMENT.match(line):
            target = Path(os.path.normpath(path.parent / match["root"]))
            return target if target.is_relative_to(ceiling) and target.suffix == ".tex" and target.is_file() else None
    return None


def project_of(path: Path, *, ceiling: Path) -> TexProject:
    """The tex project of *path*, reading only inside *ceiling*.

    - A `.tex` file's root: the one its `% !TEX root` comment names, else itself, else the default root of its folder.
      Without any, the root documents of its folder and the two above are the candidates
    - Another file's root: the default root of the nearest of these folders that has one, never with candidates
    """
    if not path.parent.is_relative_to(ceiling):
        return TexProject(path.parent, None, [])
    levels = [path.parent, *path.parent.parents][: _ANCESTOR_LEVELS + 1]
    folders = [folder for folder in levels if folder.is_relative_to(ceiling)]
    candidates: list[Path] = []
    if path.suffix == ".tex":
        root = _magic_root(path, ceiling) or (path if is_root_document(path) else None) or _default_root(path.parent)
        if root is None:
            candidates = [candidate for folder in folders for candidate in _roots_in(folder)]
    else:
        root = next((found for folder in folders if (found := _default_root(folder))), None)
    return TexProject(root.parent if root else path.parent, root, candidates)


def set_root(path: Path, root: Path) -> None:
    """Make a `% !TEX root` comment naming *root* the first line of *path*, in place of its current one."""
    root_line = f"% !TEX root = {Path(os.path.relpath(root, path.parent)).as_posix()}\n"
    rewrite_text(path, lambda text: _with_root_line(text, root_line))


def _with_root_line(text: str, root_line: str) -> str:
    lines = text.splitlines(keepends=True)
    head = [line for line in lines[:MAGIC_COMMENT_LINES] if not ROOT_COMMENT.match(line)]
    return "".join([root_line, *head, *lines[MAGIC_COMMENT_LINES:]])


def new_file_content(path: Path, root: Path | None) -> str:
    """What a new file at *path* starts with: a `.tex` file names its *root*, or is a document of its own without one."""
    if path.suffix != ".tex":
        return ""
    return NEW_DOCUMENT if root is None else f"% !TEX root = {Path(os.path.relpath(root, path.parent)).as_posix()}\n\n"


