# `src/lib/host_files/latex.py`

Builds LaTeX documents with latexmk and finds the root document of a LaTeX project.

Consumes:
- `latexmk`, cross-process file locks
- The locked, atomic text rewrite of `disk_files` for edits of a source
- The environment for user programs and the ownership mark of `process_owner`, for the latexmk process

Provides:
- One build at a time per file, immutable published PDFs, project detection, root comment and package insertion

Invariants:
- Builds run without latexmkrc and without shell escape
- latexmk gets no backend-only variables, such as the database URL: it runs on documents from the host's folders

Facts:
- latexmk is marked as the backend's child, so that the backend's process cleanup finds it and its descendants
- Adding a package and setting the root comment rewrite the file under its save lock, so they block while a save runs; neither is recorded in the change log
- Adding a package leaves a root that cannot be read, decoded or written as it is

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/host_files/disk_files.py`](disk_files.py.md)
- [`src/lib/host_files/tex_source.py`](tex_source.py.md)

## Imported by

- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)
- [`src/lib/host_files/file_walk.py`](file_walk.py.md)
- [`src/lib/host_files/file_watch.py`](file_watch.py.md)
- [`src/lib/host_files/latex_references.py`](latex_references.py.md)
- [`src/lib/host_files/synctex.py`](synctex.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILD_DIRECTORY`](#interface-BUILD_DIRECTORY) | constant | ×2 | ×2 |  | `src/lib/host_files/latex.py:27` |
| [`build_output`](#interface-build_output) | function | ×1 | ×4 | Where a build of *root* writes its output with *suffix*, such as `.pdf`. | `src/lib/host_files/latex.py:309-311` |
| [`holds_root_document`](#interface-holds_root_document) | function | ×1 | ×1 |  | `src/lib/host_files/latex.py:396-397` |
| [`is_build_output`](#interface-is_build_output) | function | ×1 | ×1 | Whether *path* is, or lies in, LaTeX build output. | `src/lib/host_files/latex.py:326-329` |
| [`is_build_output_name`](#interface-is_build_output_name) | function | ×1 | ×1 | Whether *name* names LaTeX build output in its folder. | `src/lib/host_files/latex.py:332-340` |
| [`LatexBuild`](#interface-LatexBuild) | class | ×0 | ×0 | Outcome of one build. A failed one still names the PDF of the last successful build, if there is one. | `src/lib/host_files/latex.py:95-102` |
| [`LatexIssue`](#interface-LatexIssue) | class | ×0 | ×0 | One TeX error, with the line and file as far as the log names them. | `src/lib/host_files/latex.py:77-82` |
| [`LatexUnavailable`](#interface-LatexUnavailable) | class | ×0 | ×0 | `latexmk` is not installed. | `src/lib/host_files/latex.py:72-73` |
| [`MAGIC_COMMENT_LINES`](#interface-MAGIC_COMMENT_LINES) | constant | ×0 | ×0 |  | `src/lib/host_files/latex.py:58` |
| [`NEW_DOCUMENT`](#interface-NEW_DOCUMENT) | constant | ×0 | ×0 |  | `src/lib/host_files/latex.py:32-41` |
| [`ROOT_COMMENT`](#interface-ROOT_COMMENT) | constant | ×0 | ×0 |  | `src/lib/host_files/latex.py:60` |
| [`TexProject`](#interface-TexProject) | class | ×0 | ×0 | A tex project, with the root documents to choose from when its root is unknown. | `src/lib/host_files/latex.py:86-91` |
| [`build`](#interface-build) | function | ×0 | ×0 | Compile *source* after any build of it that already runs. TeX errors and a timeout are part of the result. | `src/lib/host_files/latex.py:214-241` |
| [`discard_build`](#interface-discard_build) | function | ×0 | ×0 | Delete all build outputs of *source*, without waiting for a running build. | `src/lib/host_files/latex.py:314-323` |
| [`engine_flag`](#interface-engine_flag) | function | ×0 | ×0 | The latexmk flag for the engine a `% !TEX program` comment at the top of *source* names, else for pdflatex. | `src/lib/host_files/latex.py:109-114` |
| [`ensure_package`](#interface-ensure_package) | function | ×0 | ×0 | Load *package* in the preamble of *root* unless *root* itself loads it already, returning whether it wrote. | `src/lib/host_files/latex.py:348-356` |
| [`is_latexmk_installed`](#interface-is_latexmk_installed) | function | ×0 | ×0 |  | `src/lib/host_files/latex.py:105-106` |
| [`is_root_document`](#interface-is_root_document) | function | ×0 | ×0 | Whether *path* has a `\documentclass` before any `\begin{document}`, comments ignored. | `src/lib/host_files/latex.py:374-387` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/latex.py:69` |
| [`new_file_content`](#interface-new_file_content) | function | ×0 | ×0 | What a new file at *path* starts with: a `.tex` file names its *root*, or is a document of its own without one. | `src/lib/host_files/latex.py:455-459` |
| [`parse_errors`](#interface-parse_errors) | function | ×0 | ×0 | The distinct TeX errors in the *output* of latexmk or TeX for *source*. | `src/lib/host_files/latex.py:117-133` |
| [`project_of`](#interface-project_of) | function | ×0 | ×0 | The tex project of *path*, reading only inside *ceiling*. | `src/lib/host_files/latex.py:422-440` |
| [`set_root`](#interface-set_root) | function | ×0 | ×0 | Make a `% !TEX root` comment naming *root* the first line of *path*, in place of its current one. | `src/lib/host_files/latex.py:443-446` |

<a id="interface-BUILD_DIRECTORY"></a>

**`BUILD_DIRECTORY`** · `src/lib/host_files/latex.py:27` · constant · ×2 files · ×2 uses

```python
BUILD_DIRECTORY
```

<a id="interface-build_output"></a>

**`build_output`** · `src/lib/host_files/latex.py:309-311` · function · ×1 files · ×4 uses

```python
def build_output(root: Path, suffix: str) -> Path
```

Where a build of *root* writes its output with *suffix*, such as `.pdf`.

<a id="interface-holds_root_document"></a>

**`holds_root_document`** · `src/lib/host_files/latex.py:396-397` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

<a id="interface-is_build_output"></a>

**`is_build_output`** · `src/lib/host_files/latex.py:326-329` · function · ×1 files · ×1 uses

```python
def is_build_output(path: Path) -> bool
```

Whether *path* is, or lies in, LaTeX build output.

<a id="interface-is_build_output_name"></a>

**`is_build_output_name`** · `src/lib/host_files/latex.py:332-340` · function · ×1 files · ×1 uses

```python
def is_build_output_name(name: str, has_sibling_file: Callable[[str], bool]) -> bool
```

Whether *name* names LaTeX build output in its folder.

An aux file (`main.aux`) counts only if *has_sibling_file* finds its source (`main.tex`).

<a id="interface-LatexBuild"></a>

**`LatexBuild`** · `src/lib/host_files/latex.py:95-102` · class · ×0 files · ×0 uses

```python
class LatexBuild
```

Outcome of one build. A failed one still names the PDF of the last successful build, if there is one.

<a id="interface-LatexIssue"></a>

**`LatexIssue`** · `src/lib/host_files/latex.py:77-82` · class · ×0 files · ×0 uses

```python
class LatexIssue
```

One TeX error, with the line and file as far as the log names them.

<a id="interface-LatexUnavailable"></a>

**`LatexUnavailable`** · `src/lib/host_files/latex.py:72-73` · class · ×0 files · ×0 uses

```python
class LatexUnavailable(RuntimeError)
```

`latexmk` is not installed.

<a id="interface-MAGIC_COMMENT_LINES"></a>

**`MAGIC_COMMENT_LINES`** · `src/lib/host_files/latex.py:58` · constant · ×0 files · ×0 uses

```python
MAGIC_COMMENT_LINES
```

<a id="interface-NEW_DOCUMENT"></a>

**`NEW_DOCUMENT`** · `src/lib/host_files/latex.py:32-41` · constant · ×0 files · ×0 uses

```python
NEW_DOCUMENT
```

<a id="interface-ROOT_COMMENT"></a>

**`ROOT_COMMENT`** · `src/lib/host_files/latex.py:60` · constant · ×0 files · ×0 uses

```python
ROOT_COMMENT
```

<a id="interface-TexProject"></a>

**`TexProject`** · `src/lib/host_files/latex.py:86-91` · class · ×0 files · ×0 uses

```python
class TexProject
```

A tex project, with the root documents to choose from when its root is unknown.

<a id="interface-build"></a>

**`build`** · `src/lib/host_files/latex.py:214-241` · function · ×0 files · ×0 uses

```python
async def build(source: Path) -> LatexBuild
```

Compile *source* after any build of it that already runs. TeX errors and a timeout are part of the result.

<a id="interface-discard_build"></a>

**`discard_build`** · `src/lib/host_files/latex.py:314-323` · function · ×0 files · ×0 uses

```python
def discard_build(source: Path) -> None
```

Delete all build outputs of *source*, without waiting for a running build.

<a id="interface-engine_flag"></a>

**`engine_flag`** · `src/lib/host_files/latex.py:109-114` · function · ×0 files · ×0 uses

```python
def engine_flag(source: str) -> str
```

The latexmk flag for the engine a `% !TEX program` comment at the top of *source* names, else for pdflatex.

<a id="interface-ensure_package"></a>

**`ensure_package`** · `src/lib/host_files/latex.py:348-356` · function · ×0 files · ×0 uses

```python
def ensure_package(root: Path, package: str) -> bool
```

Load *package* in the preamble of *root* unless *root* itself loads it already, returning whether it wrote.

A root that cannot be read, decoded or written stays as it is.

<a id="interface-is_latexmk_installed"></a>

**`is_latexmk_installed`** · `src/lib/host_files/latex.py:105-106` · function · ×0 files · ×0 uses

```python
def is_latexmk_installed() -> bool
```

<a id="interface-is_root_document"></a>

**`is_root_document`** · `src/lib/host_files/latex.py:374-387` · function · ×0 files · ×0 uses

```python
def is_root_document(path: Path) -> bool
```

Whether *path* has a `\documentclass` before any `\begin{document}`, comments ignored.

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/latex.py:69` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-new_file_content"></a>

**`new_file_content`** · `src/lib/host_files/latex.py:455-459` · function · ×0 files · ×0 uses

```python
def new_file_content(path: Path, root: Path | None) -> str
```

What a new file at *path* starts with: a `.tex` file names its *root*, or is a document of its own without one.

<a id="interface-parse_errors"></a>

**`parse_errors`** · `src/lib/host_files/latex.py:117-133` · function · ×0 files · ×0 uses

```python
def parse_errors(output: str, source: Path) -> list[LatexIssue]
```

The distinct TeX errors in the *output* of latexmk or TeX for *source*.

An error outside the folder of *source*, as in a package, names its file and line in the message only.

<a id="interface-project_of"></a>

**`project_of`** · `src/lib/host_files/latex.py:422-440` · function · ×0 files · ×0 uses

```python
def project_of(path: Path, *, ceiling: Path) -> TexProject
```

The tex project of *path*, reading only inside *ceiling*.

- A `.tex` file's root: the one its `% !TEX root` comment names, else itself, else the default root of its folder.
  Without any, the root documents of its folder and the two above are the candidates
- Another file's root: the default root of the nearest of these folders that has one, never with candidates

<a id="interface-set_root"></a>

**`set_root`** · `src/lib/host_files/latex.py:443-446` · function · ×0 files · ×0 uses

```python
def set_root(path: Path, root: Path) -> None
```

Make a `% !TEX root` comment naming *root* the first line of *path*, in place of its current one.
