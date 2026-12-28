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
| [`LatexTemplates`](#interface-LatexTemplates) | class | ×0 | ×0 | The template set a presentation uses and that set's slides, null and none for any other document. | `src/backend/routes/latex.py:52-56` |
| [`SynctexClickedSource`](#interface-SynctexClickedSource) | class | ×0 | ×0 | The source of a clicked character, *column* counts UTF-8 bytes from 0 and is 0 when unknown. | `src/backend/routes/latex.py:88-91` |
| [`SynctexLine`](#interface-SynctexLine) | class | ×0 | ×0 | A 1-based line of the source *file* of the root document *path*, both absolute. | `src/backend/routes/latex.py:94-99` |
| [`SynctexPage`](#interface-SynctexPage) | class | ×0 | ×0 | A 1-based page of the PDF of the root document *path*. | `src/backend/routes/latex.py:214-218` |
| [`SynctexPoint`](#interface-SynctexPoint) | class | ×0 | ×0 | A clicked point of the PDF of the root document *path*, in PDF points from the top-left corner of the 1-based *page*. | `src/backend/routes/latex.py:66-78` |
| [`SynctexSource`](#interface-SynctexSource) | class | ×0 | ×0 | A 1-based line of an absolute source file. | `src/backend/routes/latex.py:81-85` |
| [`TemplateSetEntry`](#interface-TemplateSetEntry) | class | ×0 | ×0 | A template set a new document can start from, shown as *label*. | `src/backend/routes/latex.py:59-63` |
| [`TexFileRequest`](#interface-TexFileRequest) | class | ×0 | ×0 | A new file in the absolute *folder*. | `src/backend/routes/latex.py:37-41` |
| [`TexPath`](#interface-TexPath) | class | ×0 | ×0 | An absolute path. | `src/backend/routes/latex.py:24-27` |
| [`TexProjectResponse`](#interface-TexProjectResponse) | class | ×0 | ×0 | The absolute paths of a tex project, with candidates for an unknown root. | `src/backend/routes/latex.py:44-49` |
| [`TexRootChoice`](#interface-TexRootChoice) | class | ×0 | ×0 | The `.tex` file *path* and the root document it belongs to, both absolute. | `src/backend/routes/latex.py:30-34` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 | The tex project the file at *path* belongs to. | `src/backend/routes/latex.py:126-128` |
| [`get_template_preview`](#interface-get_template_preview) | function | ×0 | ×0 | The preview PNG of slide `&lt;group>/&lt;name>` of template set *theme*, 404 without one. | `src/backend/routes/latex.py:147-153` |
| [`get_template_sets`](#interface-get_template_sets) | function | ×0 | ×0 | The template sets a new document can start from, by name. | `src/backend/routes/latex.py:132-134` |
| [`get_templates`](#interface-get_templates) | function | ×0 | ×0 | The template set the root document *root* uses, with its slides. | `src/backend/routes/latex.py:138-143` |
| [`post_build`](#interface-post_build) | function | ×0 | ×0 |  | `src/backend/routes/latex.py:119-122` |
| [`post_file`](#interface-post_file) | function | ×0 | ×0 | Create a file in *folder*. A `.tex` file names the folder's root document, or is a new document in a folder without one. | `src/backend/routes/latex.py:195-211` |
| [`post_root`](#interface-post_root) | function | ×0 | ×0 | Make *root* the root document of the `.tex` file *path* by writing its `% !TEX root` comment. | `src/backend/routes/latex.py:180-191` |
| [`post_synctex`](#interface-post_synctex) | function | ×0 | ×0 | The source line and column of a point of the last built PDF, 404 without a match. | `src/backend/routes/latex.py:157-164` |
| [`post_synctex_slide`](#interface-post_synctex_slide) | function | ×0 | ×0 | The source line below which a new frame follows the slide on a page of the last built PDF, 404 without one. | `src/backend/routes/latex.py:222-228` |
| [`post_synctex_view`](#interface-post_synctex_view) | function | ×0 | ×0 | Where a source line lands in the last built PDF, 404 without a match. | `src/backend/routes/latex.py:168-176` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/latex.py:19` |

<a id="interface-LatexTemplates"></a>

**`LatexTemplates`** · `src/backend/routes/latex.py:52-56` · class · ×0 files · ×0 uses

```python
class LatexTemplates(BaseModel)
```

The template set a presentation uses and that set's slides, null and none for any other document.

<a id="interface-SynctexClickedSource"></a>

**`SynctexClickedSource`** · `src/backend/routes/latex.py:88-91` · class · ×0 files · ×0 uses

```python
class SynctexClickedSource(SynctexSource)
```

The source of a clicked character, *column* counts UTF-8 bytes from 0 and is 0 when unknown.

<a id="interface-SynctexLine"></a>

**`SynctexLine`** · `src/backend/routes/latex.py:94-99` · class · ×0 files · ×0 uses

```python
class SynctexLine(BaseModel)
```

A 1-based line of the source *file* of the root document *path*, both absolute.

<a id="interface-SynctexPage"></a>

**`SynctexPage`** · `src/backend/routes/latex.py:214-218` · class · ×0 files · ×0 uses

```python
class SynctexPage(BaseModel)
```

A 1-based page of the PDF of the root document *path*.

<a id="interface-SynctexPoint"></a>

**`SynctexPoint`** · `src/backend/routes/latex.py:66-78` · class · ×0 files · ×0 uses

```python
class SynctexPoint(BaseModel)
```

A clicked point of the PDF of the root document *path*, in PDF points from the top-left corner of the 1-based *page*.

*offset* is the clicked character in *word*, *occurrence* counts equal words of the rendered line before it, both from 0.

<a id="interface-SynctexSource"></a>

**`SynctexSource`** · `src/backend/routes/latex.py:81-85` · class · ×0 files · ×0 uses

```python
class SynctexSource(BaseModel)
```

A 1-based line of an absolute source file.

<a id="interface-TemplateSetEntry"></a>

**`TemplateSetEntry`** · `src/backend/routes/latex.py:59-63` · class · ×0 files · ×0 uses

```python
class TemplateSetEntry(BaseModel)
```

A template set a new document can start from, shown as *label*.

<a id="interface-TexFileRequest"></a>

**`TexFileRequest`** · `src/backend/routes/latex.py:37-41` · class · ×0 files · ×0 uses

```python
class TexFileRequest(BaseModel)
```

A new file in the absolute *folder*.

<a id="interface-TexPath"></a>

**`TexPath`** · `src/backend/routes/latex.py:24-27` · class · ×0 files · ×0 uses

```python
class TexPath(BaseModel)
```

An absolute path.

<a id="interface-TexProjectResponse"></a>

**`TexProjectResponse`** · `src/backend/routes/latex.py:44-49` · class · ×0 files · ×0 uses

```python
class TexProjectResponse(BaseModel)
```

The absolute paths of a tex project, with candidates for an unknown root.

<a id="interface-TexRootChoice"></a>

**`TexRootChoice`** · `src/backend/routes/latex.py:30-34` · class · ×0 files · ×0 uses

```python
class TexRootChoice(BaseModel)
```

The `.tex` file *path* and the root document it belongs to, both absolute.

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/latex.py:126-128` · function · ×0 files · ×0 uses

```python
def get_project(path: str, roots: FileRoots = Depends(get_file_roots)) -> TexProjectResponse
```

The tex project the file at *path* belongs to.

<a id="interface-get_template_preview"></a>

**`get_template_preview`** · `src/backend/routes/latex.py:147-153` · function · ×0 files · ×0 uses

```python
def get_template_preview(theme: str, group: str, name: str) -> FileResponse
```

The preview PNG of slide `<group>/<name>` of template set *theme*, 404 without one.

<a id="interface-get_template_sets"></a>

**`get_template_sets`** · `src/backend/routes/latex.py:132-134` · function · ×0 files · ×0 uses

```python
def get_template_sets() -> list[TemplateSetEntry]
```

The template sets a new document can start from, by name.

<a id="interface-get_templates"></a>

**`get_templates`** · `src/backend/routes/latex.py:138-143` · function · ×0 files · ×0 uses

```python
def get_templates(root: str, roots: FileRoots = Depends(get_file_roots)) -> LatexTemplates
```

The template set the root document *root* uses, with its slides.

<a id="interface-post_build"></a>

**`post_build`** · `src/backend/routes/latex.py:119-122` · function · ×0 files · ×0 uses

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

Create a file in *folder*. A `.tex` file names the folder's root document, or is a new document in a folder without one.

<a id="interface-post_root"></a>

**`post_root`** · `src/backend/routes/latex.py:180-191` · function · ×0 files · ×0 uses

```python
def post_root(
    body: TexRootChoice, roots: FileRoots = Depends(get_file_roots), files: DiskFiles = Depends(get_disk_files),
) -> TexProjectResponse
```

Make *root* the root document of the `.tex` file *path* by writing its `% !TEX root` comment.

<a id="interface-post_synctex"></a>

**`post_synctex`** · `src/backend/routes/latex.py:157-164` · function · ×0 files · ×0 uses

```python
def post_synctex(body: SynctexPoint, roots: FileRoots = Depends(get_file_roots)) -> SynctexClickedSource
```

The source line and column of a point of the last built PDF, 404 without a match.

<a id="interface-post_synctex_slide"></a>

**`post_synctex_slide`** · `src/backend/routes/latex.py:222-228` · function · ×0 files · ×0 uses

```python
def post_synctex_slide(body: SynctexPage, roots: FileRoots = Depends(get_file_roots)) -> SynctexSource
```

The source line below which a new frame follows the slide on a page of the last built PDF, 404 without one.

<a id="interface-post_synctex_view"></a>

**`post_synctex_view`** · `src/backend/routes/latex.py:168-176` · function · ×0 files · ×0 uses

```python
def post_synctex_view(body: SynctexLine, roots: FileRoots = Depends(get_file_roots)) -> synctex.SynctexSpot
```

Where a source line lands in the last built PDF, 404 without a match.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/latex.py:19` · constant · ×0 files · ×0 uses

```python
router
```
