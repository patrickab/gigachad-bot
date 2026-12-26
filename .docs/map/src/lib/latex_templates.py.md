# `src/lib/latex_templates.py`

Loads the LaTeX template sets that new documents and presentation slides are made from.

A template set is a folder in `templates/latex` with a manifest and a starting document. Presentation sets also hold slide primitives: ready-made example slides, each with a preview picture, that can be inserted into a talk. The script that renders those previews uses this module too.

Consumes:
- Each set's `template.toml` and `skeleton.tex`
- Slide files `primitives/<group>/<NN>-<name>.tex`: a header line `% <Label>: <description>` and exactly one frame
- Preview pictures below the set's `previews` folder

Provides:
- The available sets, and the one a presentation uses according to its `\usetheme` line
- The slides of a set in group and number order
- Filling a new document folder from a set

State:
- Loaded sets are cached per process by the manifest's modification time, slides by those of their files and previews

Facts:
- A malformed manifest or slide is only logged and left out, so a missing entry in the app means a look at the log
- A presentation set must have the same folder name as its Beamer theme, otherwise it is not recognized in a document
- A slide's id has no number, so renumbering is safe while renaming or moving to another group changes the id
- Filling a folder refuses an existing `main.tex` but overwrites the set's other files

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/tex_source.py`](tex_source.py.md)

## Imported by

- [`src/backend/routes/latex.py`](../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)
- [`templates/latex/render.py`](../../templates/latex/render.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IMAGE_DIRECTORY`](#interface-IMAGE_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/latex_templates.py:27` |
| [`LatexPrimitive`](#interface-LatexPrimitive) | class | ×0 | ×0 | One slide of a template set: id `&lt;group>/&lt;name>`, its group's label, the label and description of its header line, the… | `src/lib/latex_templates.py:40-50` |
| [`PrimitiveGroup`](#interface-PrimitiveGroup) | class | ×0 | ×0 | A group of primitives, the folder `primitives/&lt;key>`, shown as *label*. | `src/lib/latex_templates.py:54-58` |
| [`TEMPLATE_SETS`](#interface-TEMPLATE_SETS) | constant | ×0 | ×0 |  | `src/lib/latex_templates.py:26` |
| [`TemplateSet`](#interface-TemplateSet) | class | ×0 | ×0 | A template set folder: its `template.toml`, `skeleton.tex`, the `files` a new document gets and, for a presentation… | `src/lib/latex_templates.py:61-136` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/latex_templates.py:36` |
| [`presentation_theme`](#interface-presentation_theme) | function | ×0 | ×0 | The presentation set the root document *root* uses: the first `\usetheme` naming one, comments ignored. None without… | `src/lib/latex_templates.py:158-166` |
| [`preview_path`](#interface-preview_path) | function | ×0 | ×0 | Where `render.py` writes the preview of the primitive file `&lt;set>/primitives/&lt;group>/&lt;NN>-&lt;name>.tex`. | `src/lib/latex_templates.py:169-171` |
| [`template_set`](#interface-template_set) | function | ×0 | ×0 | The template set *name*, None for any other name. | `src/lib/latex_templates.py:153-155` |
| [`template_sets`](#interface-template_sets) | function | ×0 | ×0 | The template sets by name, the folders of `TEMPLATE_SETS` holding `template.toml` and `skeleton.tex`. A malformed… | `src/lib/latex_templates.py:139-150` |

<a id="interface-IMAGE_DIRECTORY"></a>

**`IMAGE_DIRECTORY`** · `src/lib/latex_templates.py:27` · constant · ×0 files · ×0 uses

```python
IMAGE_DIRECTORY
```

<a id="interface-LatexPrimitive"></a>

**`LatexPrimitive`** · `src/lib/latex_templates.py:40-50` · class · ×0 files · ×0 uses

```python
class LatexPrimitive
```

One slide of a template set: id `<group>/<name>`, its group's label, the label and description of its header line, the description's plain first clause, its frame and the version (mtime in ms) of its preview PNG, None without one.

<a id="interface-PrimitiveGroup"></a>

**`PrimitiveGroup`** · `src/lib/latex_templates.py:54-58` · class · ×0 files · ×0 uses

```python
class PrimitiveGroup
```

A group of primitives, the folder `primitives/<key>`, shown as *label*.

<a id="interface-TEMPLATE_SETS"></a>

**`TEMPLATE_SETS`** · `src/lib/latex_templates.py:26` · constant · ×0 files · ×0 uses

```python
TEMPLATE_SETS
```

<a id="interface-TemplateSet"></a>

**`TemplateSet`** · `src/lib/latex_templates.py:61-136` · class · ×0 files · ×0 uses

```python
class TemplateSet
```

A template set folder: its `template.toml`, `skeleton.tex`, the `files` a new document gets and, for a presentation set, the slides in `primitives/`.

<a id="interface-log"></a>

**`log`** · `src/lib/latex_templates.py:36` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-presentation_theme"></a>

**`presentation_theme`** · `src/lib/latex_templates.py:158-166` · function · ×0 files · ×0 uses

```python
def presentation_theme(root: Path) -> TemplateSet | None
```

The presentation set the root document *root* uses: the first `\usetheme` naming one, comments ignored. None without one.

<a id="interface-preview_path"></a>

**`preview_path`** · `src/lib/latex_templates.py:169-171` · function · ×0 files · ×0 uses

```python
def preview_path(path: Path) -> Path
```

Where `render.py` writes the preview of the primitive file `<set>/primitives/<group>/<NN>-<name>.tex`.

<a id="interface-template_set"></a>

**`template_set`** · `src/lib/latex_templates.py:153-155` · function · ×0 files · ×0 uses

```python
def template_set(name: str) -> TemplateSet | None
```

The template set *name*, None for any other name.

<a id="interface-template_sets"></a>

**`template_sets`** · `src/lib/latex_templates.py:139-150` · function · ×0 files · ×0 uses

```python
def template_sets() -> list[TemplateSet]
```

The template sets by name, the folders of `TEMPLATE_SETS` holding `template.toml` and `skeleton.tex`. A malformed `template.toml` is logged and skipped.
