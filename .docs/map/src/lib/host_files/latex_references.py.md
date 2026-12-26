# `src/lib/host_files/latex_references.py`

Repoints the references a LaTeX project holds to a file that was renamed.

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/latex.py`](latex.py.md)

## Imported by

- [`src/lib/content/document_service.py`](../content/document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/host_files/latex_references.py:11` |
| [`rewrite_references`](#interface-rewrite_references) | function | ×0 | ×0 | Make every reference in the `.tex` and `.bib` files under *folder* that resolves to *renamed_from* resolve to… | `src/lib/host_files/latex_references.py:33-59` |

<a id="interface-logger"></a>

**`logger`** · `src/lib/host_files/latex_references.py:11` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-rewrite_references"></a>

**`rewrite_references`** · `src/lib/host_files/latex_references.py:33-59` · function · ×0 files · ×0 uses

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
