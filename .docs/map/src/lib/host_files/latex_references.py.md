# `src/lib/host_files/latex_references.py`

Repoints the references a LaTeX project holds to a file that was renamed.

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/disk_files.py`](disk_files.py.md)
- [`src/lib/host_files/latex.py`](latex.py.md)

## Imported by

- [`src/lib/content/document_service.py`](../content/document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_references.py:13` |
| [`rewrite_references`](#interface-rewrite_references) | function | ×0 | ×0 | Repoint the references in the `.tex` and `.bib` files under *folder*, returning the files it rewrote. | `src/lib/host_files/latex_references.py:35-56` |

<a id="interface-logger"></a>

**`logger`** · `src/lib/host_files/latex_references.py:13` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-rewrite_references"></a>

**`rewrite_references`** · `src/lib/host_files/latex_references.py:35-56` · function · ×0 files · ×0 uses

```python
def rewrite_references(folder: Path, renamed_from: Path, renamed_to: Path) -> list[Path]
```

Repoint the references in the `.tex` and `.bib` files under *folder*, returning the files it rewrote.

- A reference keeps its form, without an extension or with `./`, as long as it still finds the renamed file
- Commented-out references stay, `% !TEX root` lines are repointed
- A file that cannot be read, decoded or written is logged and skipped
- Blocks while a save of one of these files runs, so never call it on the event loop
