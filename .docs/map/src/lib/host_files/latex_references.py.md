# `src/lib/host_files/latex_references.py`

Updates the references in a LaTeX project's sources after a file they point to was renamed.

Consumes:
- The `.tex` and `.bib` files under the project folder, rewritten through `rewrite_text`

Provides:
- `rewrite_references`: the list of files it rewrote; an unreadable or unwritable file is logged and skipped
- A reference keeps its form (no extension, leading `./`) while it still finds the renamed file

Facts:
- Only `includegraphics`, `input`, `include`, `includeonly`, `bibliography`, `addbibresource` and `% !TEX root` comments are repointed; commented-out commands stay
- Command paths are resolved against the project folder, `% !TEX root` paths against the file's own folder
- Only renames of `.tex`, `.bib` and graphics files do anything, and only files whose text holds the old stem are rewritten
- Hidden folders, `node_modules` and build output are not searched
- It records no change for other devices and blocks on file locks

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
