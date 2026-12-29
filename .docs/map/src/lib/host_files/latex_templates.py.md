# `src/lib/host_files/latex_templates.py`

Reads the LaTeX template sets and their ready-made slides, and starts new documents from them.

A template set is what a new document is copied from; a presentation set also offers slides the user can insert. The LaTeX and workbench routes, workbench chats and the template preview renderer use it.

Consumes:
- `templates/latex/<set>/`: `skeleton.tex`, `template.toml` and `primitives/<group>/<NN>-<name>.tex` with preview PNGs under `previews/`

Provides:
- The sets by name, the set whose theme a root document uses, and their slides ordered by group, then number
- `populate`: writes `main.tex`, the set's files and an empty `imgs/` into a folder
- A malformed set or slide is logged and skipped

Invariants:
- A slide file is a header line `% <Label>: <description>` followed by exactly one `frame` environment
- A presentation set's folder name must equal its `\usetheme` name, else documents are not matched to it

State:
- Sets are cached by the manifest's mtime, each set's slides by the mtimes of slide files and previews

Facts:
- A set rejected for a missing listed file stays rejected until `template.toml` changes or the process restarts
- `populate` raises `FileExistsError` for an existing `main.tex`, but also for an existing `imgs/`, after it has written the files
- `populate` overwrites existing files named like the set's `files`

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/host_files/tex_source.py`](tex_source.py.md)

## Imported by

- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)
- [`templates/latex/render.py`](../../../templates/latex/render.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IMAGE_DIRECTORY`](#interface-IMAGE_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:21` |
| [`LatexPrimitive`](#interface-LatexPrimitive) | class | ×0 | ×0 | A ready-made slide of a template set, *text* is its LaTeX and *preview* the version of its preview PNG, if it has one. | `src/lib/host_files/latex_templates.py:34-44` |
| [`PrimitiveGroup`](#interface-PrimitiveGroup) | class | ×0 | ×0 | The slides in the folder `primitives/&lt;key>`, shown as *label*. | `src/lib/host_files/latex_templates.py:48-52` |
| [`TEMPLATE_SETS`](#interface-TEMPLATE_SETS) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:20` |
| [`TemplateSet`](#interface-TemplateSet) | class | ×0 | ×0 | One template set: what a new document starts from and, for a presentation set, its slides. | `src/lib/host_files/latex_templates.py:64-136` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:30` |
| [`presentation_theme`](#interface-presentation_theme) | function | ×0 | ×0 | The presentation set whose theme the root document *root* uses. | `src/lib/host_files/latex_templates.py:157-165` |
| [`preview_path`](#interface-preview_path) | function | ×0 | ×0 | Where the preview PNG of the slide file *path* lies, whether or not it exists. | `src/lib/host_files/latex_templates.py:168-170` |
| [`template_set`](#interface-template_set) | function | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:153-154` |
| [`template_sets`](#interface-template_sets) | function | ×0 | ×0 | The template sets by name. One with a malformed `template.toml` is logged and skipped. | `src/lib/host_files/latex_templates.py:139-150` |

<a id="interface-IMAGE_DIRECTORY"></a>

**`IMAGE_DIRECTORY`** · `src/lib/host_files/latex_templates.py:21` · constant · ×0 files · ×0 uses

```python
IMAGE_DIRECTORY
```

<a id="interface-LatexPrimitive"></a>

**`LatexPrimitive`** · `src/lib/host_files/latex_templates.py:34-44` · class · ×0 files · ×0 uses

```python
class LatexPrimitive
```

A ready-made slide of a template set, *text* is its LaTeX and *preview* the version of its preview PNG, if it has one.

<a id="interface-PrimitiveGroup"></a>

**`PrimitiveGroup`** · `src/lib/host_files/latex_templates.py:48-52` · class · ×0 files · ×0 uses

```python
class PrimitiveGroup
```

The slides in the folder `primitives/<key>`, shown as *label*.

<a id="interface-TEMPLATE_SETS"></a>

**`TEMPLATE_SETS`** · `src/lib/host_files/latex_templates.py:20` · constant · ×0 files · ×0 uses

```python
TEMPLATE_SETS
```

<a id="interface-TemplateSet"></a>

**`TemplateSet`** · `src/lib/host_files/latex_templates.py:64-136` · class · ×0 files · ×0 uses

```python
class TemplateSet
```

One template set: what a new document starts from and, for a presentation set, its slides.

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/latex_templates.py:30` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-presentation_theme"></a>

**`presentation_theme`** · `src/lib/host_files/latex_templates.py:157-165` · function · ×0 files · ×0 uses

```python
def presentation_theme(root: Path) -> TemplateSet | None
```

The presentation set whose theme the root document *root* uses.

<a id="interface-preview_path"></a>

**`preview_path`** · `src/lib/host_files/latex_templates.py:168-170` · function · ×0 files · ×0 uses

```python
def preview_path(path: Path) -> Path
```

Where the preview PNG of the slide file *path* lies, whether or not it exists.

<a id="interface-template_set"></a>

**`template_set`** · `src/lib/host_files/latex_templates.py:153-154` · function · ×0 files · ×0 uses

```python
def template_set(name: str) -> TemplateSet | None
```

<a id="interface-template_sets"></a>

**`template_sets`** · `src/lib/host_files/latex_templates.py:139-150` · function · ×0 files · ×0 uses

```python
def template_sets() -> list[TemplateSet]
```

The template sets by name. One with a malformed `template.toml` is logged and skipped.
