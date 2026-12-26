# `src/lib/latex.py`

Builds PDFs from LaTeX files and works out which main document a file of a LaTeX project belongs to.

Compiling runs `latexmk` in the source's folder, with its output in a hidden build folder there, and reports errors by file and line. Because a project is often split over several files, the module also finds the root document (the one that gets compiled) for any chapter, image or bibliography file.

Consumes:
- `latexmk` and a TeX distribution on the host
- `% !TEX root` and `% !TEX program` comments in the first five lines of a file
- The cross-process lock, so that two backend workers never build one document at once

Provides:
- Build results with errors, a log tail and the path of the last good PDF
- The project of a file: its folder, its root document or the candidates to choose from
- The rule for which files are build output, used by listings and file watching
- Edits to sources: choosing the root document, adding a needed package, the text of a new document

Invariants:
- latexmk is started with `-norc`: it runs rc files as Perl, so a cloned repository's latexmkrc would run code as the host user
- One build at a time per source file over all backend processes that share a state folder
- A published PDF is never changed: a successful build is published under a name from its content hash, since the viewer reads it in byte ranges
- The root document search never reads above the ceiling the caller gives

State:
- Build output in `.latex-build` beside the source, with the three newest published PDFs per document
- The build lock lies in the app's state folder, not in `.latex-build`: discarding a build cannot remove it, and a read-only folder still gets latexmk's own error

Facts:
- A failed build still returns the PDF of an earlier successful one, so check `ok` and not the path
- latexmk runs without `-g`, so an unchanged document runs no TeX; a failed run that wrote no new log (latexmk's cached failure) is repeated once with `-g`, else its TeX errors are missing and a package installed since is not seen
- A timeout after 120 seconds kills the whole process group, because latexmk starts the TeX engine as a child
- TeX's 79-character log wrapping is switched off, it would cut error messages
- `build_output` points to TeX's own PDF, which is rewritten in place during a build
- Discarding a build does not wait for a build that is running
- Adding a package looks only at the root file, so one loaded through an included preamble is added again
- Adding a package or a root comment rewrites the file without a lock against a concurrent save

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/file_lock.py`](file_lock.py.md)
- [`src/lib/tex_source.py`](tex_source.py.md)

## Imported by

- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/latex.py`](../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/file_walk.py`](file_walk.py.md)
- [`src/lib/file_watch.py`](file_watch.py.md)
- [`src/lib/latex_references.py`](latex_references.py.md)
- [`src/lib/synctex.py`](synctex.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILD_DIRECTORY`](#interface-BUILD_DIRECTORY) | constant | ×2 | ×3 |  | `src/lib/latex.py:39` |
| [`aux_source_name`](#interface-aux_source_name) | function | ×1 | ×1 | Name of the `.tex` file whose aux file *name* would be (`main.aux` -> `main.tex`), None without an aux suffix. | `src/lib/latex.py:365-368` |
| [`build_output`](#interface-build_output) | function | ×1 | ×4 | Locate the build output of *root* with *suffix* (`.pdf`, `.synctex.gz`). | `src/lib/latex.py:338-340` |
| [`holds_root_document`](#interface-holds_root_document) | function | ×1 | ×1 | Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder. | `src/lib/latex.py:430-432` |
| [`is_build_output`](#interface-is_build_output) | function | ×1 | ×1 | Whether *path* is LaTeX build output: inside `.latex-build/`, a `*.view.pdf`, or an aux file of a sibling `.tex`. | `src/lib/latex.py:357-362` |
| [`LatexBuild`](#interface-LatexBuild) | class | ×0 | ×0 | Outcome of one build, `pdf_path` is the PDF of the last successful build (possibly an earlier one) or None. | `src/lib/latex.py:110-117` |
| [`LatexIssue`](#interface-LatexIssue) | class | ×0 | ×0 | One TeX error, `line` is None when the log does not name a line of a project file. | `src/lib/latex.py:89-97` |
| [`LatexUnavailable`](#interface-LatexUnavailable) | class | ×0 | ×0 | `latexmk` is not installed. | `src/lib/latex.py:84-85` |
| [`MAGIC_COMMENT_LINES`](#interface-MAGIC_COMMENT_LINES) | constant | ×0 | ×0 |  | `src/lib/latex.py:70` |
| [`NEW_DOCUMENT`](#interface-NEW_DOCUMENT) | constant | ×0 | ×0 |  | `src/lib/latex.py:44-53` |
| [`ROOT_COMMENT`](#interface-ROOT_COMMENT) | constant | ×0 | ×0 |  | `src/lib/latex.py:72` |
| [`TexProject`](#interface-TexProject) | class | ×0 | ×0 | A tex project: its *folder*, its *root* document (None when unknown) and, without one, the root documents to choose… | `src/lib/latex.py:101-106` |
| [`build`](#interface-build) | function | ×0 | ×0 | Compile *source* with latexmk, waiting for a build of the same file already running. | `src/lib/latex.py:232-262` |
| [`discard_build`](#interface-discard_build) | function | ×0 | ×0 | Delete `&lt;directory>/.latex-build/&lt;stem>.*` of *source*. | `src/lib/latex.py:343-354` |
| [`engine_flag`](#interface-engine_flag) | function | ×0 | ×0 | The latexmk flag for the `% !TEX program = ...` magic comment in the first lines of *source*, `-pdf` without one. | `src/lib/latex.py:124-129` |
| [`ensure_package`](#interface-ensure_package) | function | ×0 | ×0 | Add `\usepackage{package}` on its own line before the `\begin{document}` line of *root* unless it loads it already. | `src/lib/latex.py:376-404` |
| [`is_latexmk_installed`](#interface-is_latexmk_installed) | function | ×0 | ×0 |  | `src/lib/latex.py:120-121` |
| [`is_root_document`](#interface-is_root_document) | function | ×0 | ×0 | Whether the `.tex` file *path* has a `\documentclass` before its `\begin{document}`, comments ignored. | `src/lib/latex.py:407-420` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/latex.py:81` |
| [`new_file_content`](#interface-new_file_content) | function | ×0 | ×0 | What a new file at *path* starts with: a `.tex` file points at its *root*, or is a new document without one. | `src/lib/latex.py:487-491` |
| [`parse_errors`](#interface-parse_errors) | function | ×0 | ×0 | TeX errors from latexmk or `.log` text: `file:line: message` lines, else `! message` lines with their `l.N` line. | `src/lib/latex.py:132-149` |
| [`project_of`](#interface-project_of) | function | ×0 | ×0 | The tex project of *path*, reading only inside *ceiling*. | `src/lib/latex.py:457-476` |
| [`set_root`](#interface-set_root) | function | ×0 | ×0 | Make `% !TEX root = &lt;root relative to the folder>` the first line of the `.tex` file *path*, replacing its current one. | `src/lib/latex.py:479-484` |

<a id="interface-BUILD_DIRECTORY"></a>

**`BUILD_DIRECTORY`** · `src/lib/latex.py:39` · constant · ×2 files · ×3 uses

```python
BUILD_DIRECTORY
```

<a id="interface-aux_source_name"></a>

**`aux_source_name`** · `src/lib/latex.py:365-368` · function · ×1 files · ×1 uses

```python
def aux_source_name(name: str) -> str | None
```

Name of the `.tex` file whose aux file *name* would be (`main.aux` -> `main.tex`), None without an aux suffix.

<a id="interface-build_output"></a>

**`build_output`** · `src/lib/latex.py:338-340` · function · ×1 files · ×4 uses

```python
def build_output(root: Path, suffix: str) -> Path
```

Locate the build output of *root* with *suffix* (`.pdf`, `.synctex.gz`).

<a id="interface-holds_root_document"></a>

**`holds_root_document`** · `src/lib/latex.py:430-432` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder.

<a id="interface-is_build_output"></a>

**`is_build_output`** · `src/lib/latex.py:357-362` · function · ×1 files · ×1 uses

```python
def is_build_output(path: Path) -> bool
```

Whether *path* is LaTeX build output: inside `.latex-build/`, a `*.view.pdf`, or an aux file of a sibling `.tex`.

<a id="interface-LatexBuild"></a>

**`LatexBuild`** · `src/lib/latex.py:110-117` · class · ×0 files · ×0 uses

```python
class LatexBuild
```

Outcome of one build, `pdf_path` is the PDF of the last successful build (possibly an earlier one) or None.

<a id="interface-LatexIssue"></a>

**`LatexIssue`** · `src/lib/latex.py:89-97` · class · ×0 files · ×0 uses

```python
class LatexIssue
```

One TeX error, `line` is None when the log does not name a line of a project file.

`file` is None when the log does not name the file.

<a id="interface-LatexUnavailable"></a>

**`LatexUnavailable`** · `src/lib/latex.py:84-85` · class · ×0 files · ×0 uses

```python
class LatexUnavailable(RuntimeError)
```

`latexmk` is not installed.

<a id="interface-MAGIC_COMMENT_LINES"></a>

**`MAGIC_COMMENT_LINES`** · `src/lib/latex.py:70` · constant · ×0 files · ×0 uses

```python
MAGIC_COMMENT_LINES
```

<a id="interface-NEW_DOCUMENT"></a>

**`NEW_DOCUMENT`** · `src/lib/latex.py:44-53` · constant · ×0 files · ×0 uses

```python
NEW_DOCUMENT
```

<a id="interface-ROOT_COMMENT"></a>

**`ROOT_COMMENT`** · `src/lib/latex.py:72` · constant · ×0 files · ×0 uses

```python
ROOT_COMMENT
```

<a id="interface-TexProject"></a>

**`TexProject`** · `src/lib/latex.py:101-106` · class · ×0 files · ×0 uses

```python
class TexProject
```

A tex project: its *folder*, its *root* document (None when unknown) and, without one, the root documents to choose from.

<a id="interface-build"></a>

**`build`** · `src/lib/latex.py:232-262` · function · ×0 files · ×0 uses

```python
async def build(source: Path) -> LatexBuild
```

Compile *source* with latexmk, waiting for a build of the same file already running.

Raises `LatexUnavailable` when `latexmk` is missing. TeX errors and timeouts are reported in the result.

<a id="interface-discard_build"></a>

**`discard_build`** · `src/lib/latex.py:343-354` · function · ×0 files · ×0 uses

```python
def discard_build(source: Path) -> None
```

Delete `<directory>/.latex-build/<stem>.*` of *source*.

The outputs of a sibling whose stem extends it (`a.b` for `a`) stay.

<a id="interface-engine_flag"></a>

**`engine_flag`** · `src/lib/latex.py:124-129` · function · ×0 files · ×0 uses

```python
def engine_flag(source: str) -> str
```

The latexmk flag for the `% !TEX program = ...` magic comment in the first lines of *source*, `-pdf` without one.

<a id="interface-ensure_package"></a>

**`ensure_package`** · `src/lib/latex.py:376-404` · function · ×0 files · ×0 uses

```python
def ensure_package(root: Path, package: str) -> bool
```

Add `\usepackage{package}` on its own line before the `\begin{document}` line of *root* unless it loads it already.

Returns whether it wrote.

Loads are looked up in *root* alone (`\usepackage`/`\RequirePackage`, comments ignored, options and lists across lines): a package
that only an `\input` preamble or a `.sty` loads is added again. The file keeps its line endings; an unreadable, non-UTF-8 or
unwritable root answers False. The read-modify-write is not locked against a concurrent save.

<a id="interface-is_latexmk_installed"></a>

**`is_latexmk_installed`** · `src/lib/latex.py:120-121` · function · ×0 files · ×0 uses

```python
def is_latexmk_installed() -> bool
```

<a id="interface-is_root_document"></a>

**`is_root_document`** · `src/lib/latex.py:407-420` · function · ×0 files · ×0 uses

```python
def is_root_document(path: Path) -> bool
```

Whether the `.tex` file *path* has a `\documentclass` before its `\begin{document}`, comments ignored.

<a id="interface-log"></a>

**`log`** · `src/lib/latex.py:81` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-new_file_content"></a>

**`new_file_content`** · `src/lib/latex.py:487-491` · function · ×0 files · ×0 uses

```python
def new_file_content(path: Path, root: Path | None) -> str
```

What a new file at *path* starts with: a `.tex` file points at its *root*, or is a new document without one.

<a id="interface-parse_errors"></a>

**`parse_errors`** · `src/lib/latex.py:132-149` · function · ×0 files · ×0 uses

```python
def parse_errors(output: str, source: Path) -> list[LatexIssue]
```

TeX errors from latexmk or `.log` text: `file:line: message` lines, else `! message` lines with their `l.N` line.

A `file:line` error names the absolute path of its file when that lies in the folder of the built *source*,
else (a package) the file and line move into the message and the line is None.

<a id="interface-project_of"></a>

**`project_of`** · `src/lib/latex.py:457-476` · function · ×0 files · ×0 uses

```python
def project_of(path: Path, *, ceiling: Path) -> TexProject
```

The tex project of *path*, reading only inside *ceiling*.

A `.tex` file's root is the one its `% !TEX root` comment names, else itself when it is a root document, else the
default root of its folder (`main.tex`, else its only root document). Without a root, `candidates` lists the root
documents of its folder and the two folders above, never above *ceiling*. Other files take the default root of the
nearest of those folders that has one and have no candidates.

<a id="interface-set_root"></a>

**`set_root`** · `src/lib/latex.py:479-484` · function · ×0 files · ×0 uses

```python
def set_root(path: Path, root: Path) -> None
```

Make `% !TEX root = <root relative to the folder>` the first line of the `.tex` file *path*, replacing its current one.
