# `src/lib/latex_references.py`

Updates the references in a LaTeX project's sources after one of its files was renamed.

Without it, renaming an image, chapter or bibliography file would break the build. It rewrites the commands that include files, and the comment that names a file's root document.

Consumes:
- The `.tex` and `.bib` files below the project folder, and the old and new path of the renamed file
- The LaTeX module's rules for comments, root lines and build output

Provides:
- The rewritten files on disk, and the list of them

Invariants:
- Everything except the matching references stays byte for byte, commented-out text included

Facts:
- Commands resolve against the project folder, but a root comment resolves against its own file's folder
- It expects the rename to have happened: whether a reference can stay without extension is checked against files on disk
- A reference without extension that now points to another format gets the full new name
- Files that cannot be read, decoded or written are logged and skipped, so a rewrite can be partial
- References built from macros, or commands outside the known list, are not followed

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/latex.py`](latex.py.md)

## Imported by

- [`src/lib/document_service.py`](document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/latex_references.py:11` |
| [`rewrite_references`](#interface-rewrite_references) | function | ×0 | ×0 | Make every reference in the `.tex` and `.bib` files under *folder* that resolves to *renamed_from* resolve to… | `src/lib/latex_references.py:33-59` |

<a id="interface-logger"></a>

**`logger`** · `src/lib/latex_references.py:11` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-rewrite_references"></a>

**`rewrite_references`** · `src/lib/latex_references.py:33-59` · function · ×0 files · ×0 uses

```python
def rewrite_references(folder: Path, renamed_from: Path, renamed_to: Path) -> list[Path]
```

Make every reference in the `.tex` and `.bib` files under *folder* that resolves to *renamed_from* resolve to *renamed_to*.

- Commands: `\includegraphics`, `\input`, `\include`, `\includeonly`, `\bibliography`, `\addbibresource`, resolved against *folder*
- The `% !TEX root` line of a file resolves against the file's own folder
- A file no command can point at (not `.tex`, `.bib` or a graphic) rewrites nothing and walks nothing
- A reference without extension stays without one while the extension is unchanged and no other format shadows it,
  else it names the new file in full. A `./` prefix stays, commented-out text is left alone
- Every other byte of a file stays, a file that cannot be read, decoded or written is logged and skipped
- Dot folders and `node_modules` are not searched
Returns the files it rewrote.
