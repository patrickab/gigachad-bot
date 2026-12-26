# `src/backend/routes/latex.py`

HTTP API for LaTeX work: build a PDF, jump between source and PDF, find project roots, offer slide templates.

A tex project is a folder holding a root `.tex` document, the one that gets compiled. The LaTeX editor in the browser uses these routes to compile, to jump between a PDF spot and its source line, and to start presentations and slides from template sets.

Consumes:
- The LaTeX and SyncTeX tools on the host; SyncTeX maps PDF points to source lines.
- File roots: which files may be compiled and how far up a project may reach.
- The template sets for presentations.

Provides:
- The project of any file: folder, root document and candidate roots.
- Jumps in both directions, always against the last build.
- New `.tex` files that already point at the project's root document, or start as a new document when there is none; other new files start empty.

Invariants:
- Every route needs host access.
- Source paths that SyncTeX reports are checked against the file roots before they are answered.
- A chosen root must be a root document inside the mount or git worktree that holds the file, or inside the home folder when neither does.

Facts:
- Choosing a root writes a `% !TEX root` line into the source file.
- A missing LaTeX or SyncTeX tool answers 503; a point or line without a match answers 404.
- Template previews are cached for a year as immutable, because their URLs carry a version.
- Only `.tex`, `.bib`, `.sty` and `.cls` files can be created.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/content/workbench.py`](../../lib/content/workbench.py.md)
- [`src/lib/foundation/naming.py`](../../lib/foundation/naming.py.md)
- [`src/lib/host_files/disk_files.py`](../../lib/host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/latex.py`](../../lib/host_files/latex.py.md)
- [`src/lib/host_files/latex_templates.py`](../../lib/host_files/latex_templates.py.md)
- [`src/lib/host_files/synctex.py`](../../lib/host_files/synctex.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexTemplates`](#interface-LatexTemplates) | class | ×0 | ×0 | The template set a root document is a presentation of (null for any other root) and that set's slides. | `src/backend/routes/latex.py:52-56` |
| [`SynctexClickedSource`](#interface-SynctexClickedSource) | class | ×0 | ×0 | The source spot of a double-clicked PDF point, with the 0-based UTF-8 byte *column* of the clicked character (0 if… | `src/backend/routes/latex.py:87-90` |
| [`SynctexLine`](#interface-SynctexLine) | class | ×0 | ×0 | A 1-based *line* of the source *file* typeset by the root document *path*, both absolute. | `src/backend/routes/latex.py:93-98` |
| [`SynctexPage`](#interface-SynctexPage) | class | ×0 | ×0 | A 1-based *page* of the PDF of the root document *path*. | `src/backend/routes/latex.py:214-218` |
| [`SynctexPoint`](#interface-SynctexPoint) | class | ×0 | ×0 | A point of the PDF of the root document *path*: 1-based *page*, PDF points from its top-left corner, the clicked… | `src/backend/routes/latex.py:66-77` |
| [`SynctexSource`](#interface-SynctexSource) | class | ×0 | ×0 | The absolute source file and 1-based line that typeset a PDF point. | `src/backend/routes/latex.py:80-84` |
| [`TemplateSetEntry`](#interface-TemplateSetEntry) | class | ×0 | ×0 | A template set a presentation starts from: its folder *name* and the *label* it is shown as. | `src/backend/routes/latex.py:59-63` |
| [`TexFileRequest`](#interface-TexFileRequest) | class | ×0 | ×0 | The new file *name* (one segment) in the absolute *folder*. | `src/backend/routes/latex.py:37-41` |
| [`TexPath`](#interface-TexPath) | class | ×0 | ×0 | Absolute path of a file. | `src/backend/routes/latex.py:24-27` |
| [`TexProjectResponse`](#interface-TexProjectResponse) | class | ×0 | ×0 | Absolute paths of a tex project's folder, root (null when unknown) and root candidates. | `src/backend/routes/latex.py:44-49` |
| [`TexRootChoice`](#interface-TexRootChoice) | class | ×0 | ×0 | The `.tex` file *path* and the root document *root* it belongs to, both absolute. | `src/backend/routes/latex.py:30-34` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 | The tex project the file at *path* belongs to. | `src/backend/routes/latex.py:125-127` |
| [`get_template_preview`](#interface-get_template_preview) | function | ×0 | ×0 | The preview PNG of primitive `&lt;group>/&lt;name>` of template set *theme*, 404 for an unknown set or primitive or without… | `src/backend/routes/latex.py:146-152` |
| [`get_template_sets`](#interface-get_template_sets) | function | ×0 | ×0 | The template sets a new presentation can start from, by name. | `src/backend/routes/latex.py:131-133` |
| [`get_templates`](#interface-get_templates) | function | ×0 | ×0 | The template set the root document *root* is a presentation of and its slides, null and none for any other root. | `src/backend/routes/latex.py:137-142` |
| [`post_build`](#interface-post_build) | function | ×0 | ×0 |  | `src/backend/routes/latex.py:118-121` |
| [`post_file`](#interface-post_file) | function | ×0 | ×0 | Create the empty file *name* in *folder*, a `.tex` file pointing at the folder's root, and record the change. | `src/backend/routes/latex.py:195-211` |
| [`post_root`](#interface-post_root) | function | ×0 | ×0 | Make *root* the root document of the `.tex` file *path* by writing its `% !TEX root` line. | `src/backend/routes/latex.py:180-191` |
| [`post_synctex`](#interface-post_synctex) | function | ×0 | ×0 | The source line and column that typeset a point of the last build of the root document *path*, 404 without a match. | `src/backend/routes/latex.py:156-164` |
| [`post_synctex_slide`](#interface-post_synctex_slide) | function | ×0 | ×0 | The source line after the slide on a page of the last build of the root document *path*: where a new frame goes, else… | `src/backend/routes/latex.py:222-229` |
| [`post_synctex_view`](#interface-post_synctex_view) | function | ×0 | ×0 | Where a line of *file* lands in the last build of the root document *path*, 404 without a match. | `src/backend/routes/latex.py:168-176` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/latex.py:19` |

<a id="interface-LatexTemplates"></a>

**`LatexTemplates`** · `src/backend/routes/latex.py:52-56` · class · ×0 files · ×0 uses

```python
class LatexTemplates(BaseModel)
```

The template set a root document is a presentation of (null for any other root) and that set's slides.

<a id="interface-SynctexClickedSource"></a>

**`SynctexClickedSource`** · `src/backend/routes/latex.py:87-90` · class · ×0 files · ×0 uses

```python
class SynctexClickedSource(SynctexSource)
```

The source spot of a double-clicked PDF point, with the 0-based UTF-8 byte *column* of the clicked character (0 if unknown).

<a id="interface-SynctexLine"></a>

**`SynctexLine`** · `src/backend/routes/latex.py:93-98` · class · ×0 files · ×0 uses

```python
class SynctexLine(BaseModel)
```

A 1-based *line* of the source *file* typeset by the root document *path*, both absolute.

<a id="interface-SynctexPage"></a>

**`SynctexPage`** · `src/backend/routes/latex.py:214-218` · class · ×0 files · ×0 uses

```python
class SynctexPage(BaseModel)
```

A 1-based *page* of the PDF of the root document *path*.

<a id="interface-SynctexPoint"></a>

**`SynctexPoint`** · `src/backend/routes/latex.py:66-77` · class · ×0 files · ×0 uses

```python
class SynctexPoint(BaseModel)
```

A point of the PDF of the root document *path*: 1-based *page*, PDF points from its top-left corner, the clicked *word*,
the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line.

<a id="interface-SynctexSource"></a>

**`SynctexSource`** · `src/backend/routes/latex.py:80-84` · class · ×0 files · ×0 uses

```python
class SynctexSource(BaseModel)
```

The absolute source file and 1-based line that typeset a PDF point.

<a id="interface-TemplateSetEntry"></a>

**`TemplateSetEntry`** · `src/backend/routes/latex.py:59-63` · class · ×0 files · ×0 uses

```python
class TemplateSetEntry(BaseModel)
```

A template set a presentation starts from: its folder *name* and the *label* it is shown as.

<a id="interface-TexFileRequest"></a>

**`TexFileRequest`** · `src/backend/routes/latex.py:37-41` · class · ×0 files · ×0 uses

```python
class TexFileRequest(BaseModel)
```

The new file *name* (one segment) in the absolute *folder*.

<a id="interface-TexPath"></a>

**`TexPath`** · `src/backend/routes/latex.py:24-27` · class · ×0 files · ×0 uses

```python
class TexPath(BaseModel)
```

Absolute path of a file.

<a id="interface-TexProjectResponse"></a>

**`TexProjectResponse`** · `src/backend/routes/latex.py:44-49` · class · ×0 files · ×0 uses

```python
class TexProjectResponse(BaseModel)
```

Absolute paths of a tex project's folder, root (null when unknown) and root candidates.

<a id="interface-TexRootChoice"></a>

**`TexRootChoice`** · `src/backend/routes/latex.py:30-34` · class · ×0 files · ×0 uses

```python
class TexRootChoice(BaseModel)
```

The `.tex` file *path* and the root document *root* it belongs to, both absolute.

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/latex.py:125-127` · function · ×0 files · ×0 uses

```python
def get_project(path: str, roots: FileRoots = Depends(get_file_roots)) -> TexProjectResponse
```

The tex project the file at *path* belongs to.

<a id="interface-get_template_preview"></a>

**`get_template_preview`** · `src/backend/routes/latex.py:146-152` · function · ×0 files · ×0 uses

```python
def get_template_preview(theme: str, group: str, name: str) -> FileResponse
```

The preview PNG of primitive `<group>/<name>` of template set *theme*, 404 for an unknown set or primitive or without one.

<a id="interface-get_template_sets"></a>

**`get_template_sets`** · `src/backend/routes/latex.py:131-133` · function · ×0 files · ×0 uses

```python
def get_template_sets() -> list[TemplateSetEntry]
```

The template sets a new presentation can start from, by name.

<a id="interface-get_templates"></a>

**`get_templates`** · `src/backend/routes/latex.py:137-142` · function · ×0 files · ×0 uses

```python
def get_templates(root: str, roots: FileRoots = Depends(get_file_roots)) -> LatexTemplates
```

The template set the root document *root* is a presentation of and its slides, null and none for any other root.

<a id="interface-post_build"></a>

**`post_build`** · `src/backend/routes/latex.py:118-121` · function · ×0 files · ×0 uses

```python
async def post_build(body: TexPath, roots: FileRoots = Depends(get_file_roots)) -> latex.LatexBuild
```

<a id="interface-post_file"></a>

**`post_file`** · `src/backend/routes/latex.py:195-211` · function · ×0 files · ×0 uses

```python
def post_file(
    body: TexFileRequest, roots: FileRoots = Depends(get_file_roots), files: DiskFiles = Depends(get_disk_files),
) -> TexPath
```

Create the empty file *name* in *folder*, a `.tex` file pointing at the folder's root, and record the change.

<a id="interface-post_root"></a>

**`post_root`** · `src/backend/routes/latex.py:180-191` · function · ×0 files · ×0 uses

```python
def post_root(
    body: TexRootChoice, roots: FileRoots = Depends(get_file_roots), files: DiskFiles = Depends(get_disk_files),
) -> TexProjectResponse
```

Make *root* the root document of the `.tex` file *path* by writing its `% !TEX root` line.

<a id="interface-post_synctex"></a>

**`post_synctex`** · `src/backend/routes/latex.py:156-164` · function · ×0 files · ×0 uses

```python
def post_synctex(body: SynctexPoint, roots: FileRoots = Depends(get_file_roots)) -> SynctexClickedSource
```

The source line and column that typeset a point of the last build of the root document *path*, 404 without a match.

<a id="interface-post_synctex_slide"></a>

**`post_synctex_slide`** · `src/backend/routes/latex.py:222-229` · function · ×0 files · ×0 uses

```python
def post_synctex_slide(body: SynctexPage, roots: FileRoots = Depends(get_file_roots)) -> SynctexSource
```

The source line after the slide on a page of the last build of the root document *path*: where a new frame goes, else 404.

<a id="interface-post_synctex_view"></a>

**`post_synctex_view`** · `src/backend/routes/latex.py:168-176` · function · ×0 files · ×0 uses

```python
def post_synctex_view(body: SynctexLine, roots: FileRoots = Depends(get_file_roots)) -> synctex.SynctexSpot
```

Where a line of *file* lands in the last build of the root document *path*, 404 without a match.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/latex.py:19` · constant · ×0 files · ×0 uses

```python
router
```
