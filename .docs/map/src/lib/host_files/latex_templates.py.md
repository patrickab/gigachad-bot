# `src/lib/host_files/latex_templates.py`

LaTeX template sets in `templates/latex`: Beamer presentations with slide primitives and plain document templates such…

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
| [`IMAGE_DIRECTORY`](#interface-IMAGE_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:27` |
| [`LatexPrimitive`](#interface-LatexPrimitive) | class | ×0 | ×0 | One slide of a template set: id `&lt;group>/&lt;name>`, its group's label, the label and description of its header line, the… | `src/lib/host_files/latex_templates.py:40-51` |
| [`PrimitiveGroup`](#interface-PrimitiveGroup) | class | ×0 | ×0 | A group of primitives, the folder `primitives/&lt;key>`, shown as *label*. | `src/lib/host_files/latex_templates.py:55-59` |
| [`TEMPLATE_SETS`](#interface-TEMPLATE_SETS) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:26` |
| [`TemplateSet`](#interface-TemplateSet) | class | ×0 | ×0 | A template set folder. | `src/lib/host_files/latex_templates.py:62-147` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_templates.py:36` |
| [`presentation_theme`](#interface-presentation_theme) | function | ×0 | ×0 | The presentation set the root document *root* uses: the first `\usetheme` naming one, comments ignored. None without… | `src/lib/host_files/latex_templates.py:172-180` |
| [`preview_path`](#interface-preview_path) | function | ×0 | ×0 | Where `render.py` writes the preview of the primitive file `&lt;set>/primitives/&lt;group>/&lt;NN>-&lt;name>.tex`. | `src/lib/host_files/latex_templates.py:183-185` |
| [`template_set`](#interface-template_set) | function | ×0 | ×0 | The template set *name*, None for any other name. | `src/lib/host_files/latex_templates.py:167-169` |
| [`template_sets`](#interface-template_sets) | function | ×0 | ×0 | The template sets by name, the folders of `TEMPLATE_SETS` holding `template.toml` and `skeleton.tex`. | `src/lib/host_files/latex_templates.py:150-164` |

<a id="interface-IMAGE_DIRECTORY"></a>

**`IMAGE_DIRECTORY`** · `src/lib/host_files/latex_templates.py:27` · constant · ×0 files · ×0 uses

```python
IMAGE_DIRECTORY
```

<a id="interface-LatexPrimitive"></a>

**`LatexPrimitive`** · `src/lib/host_files/latex_templates.py:40-51` · class · ×0 files · ×0 uses

```python
class LatexPrimitive
```

One slide of a template set: id `<group>/<name>`, its group's label, the label and description of its header line, the description's plain first clause, its frame and the version (mtime in ms) of its preview PNG, None without one.

<a id="interface-PrimitiveGroup"></a>

**`PrimitiveGroup`** · `src/lib/host_files/latex_templates.py:55-59` · class · ×0 files · ×0 uses

```python
class PrimitiveGroup
```

A group of primitives, the folder `primitives/<key>`, shown as *label*.

<a id="interface-TEMPLATE_SETS"></a>

**`TEMPLATE_SETS`** · `src/lib/host_files/latex_templates.py:26` · constant · ×0 files · ×0 uses

```python
TEMPLATE_SETS
```

<a id="interface-TemplateSet"></a>

**`TemplateSet`** · `src/lib/host_files/latex_templates.py:62-147` · class · ×0 files · ×0 uses

```python
class TemplateSet
```

A template set folder.

Its `template.toml`, `skeleton.tex`, the `files` a new document gets and, for a presentation set, the slides in `primitives/`.

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/latex_templates.py:36` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-presentation_theme"></a>

**`presentation_theme`** · `src/lib/host_files/latex_templates.py:172-180` · function · ×0 files · ×0 uses

```python
def presentation_theme(root: Path) -> TemplateSet | None
```

The presentation set the root document *root* uses: the first `\usetheme` naming one, comments ignored. None without one.

<a id="interface-preview_path"></a>

**`preview_path`** · `src/lib/host_files/latex_templates.py:183-185` · function · ×0 files · ×0 uses

```python
def preview_path(path: Path) -> Path
```

Where `render.py` writes the preview of the primitive file `<set>/primitives/<group>/<NN>-<name>.tex`.

<a id="interface-template_set"></a>

**`template_set`** · `src/lib/host_files/latex_templates.py:167-169` · function · ×0 files · ×0 uses

```python
def template_set(name: str) -> TemplateSet | None
```

The template set *name*, None for any other name.

<a id="interface-template_sets"></a>

**`template_sets`** · `src/lib/host_files/latex_templates.py:150-164` · function · ×0 files · ×0 uses

```python
def template_sets() -> list[TemplateSet]
```

The template sets by name, the folders of `TEMPLATE_SETS` holding `template.toml` and `skeleton.tex`.

A malformed `template.toml` is logged and skipped.
