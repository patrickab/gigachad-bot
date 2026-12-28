# `src/lib/host_files/wiki_links.py`

Turns Obsidian-style markdown into standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted…

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)
- [`src/lib/host_files/file_walk.py`](file_walk.py.md)

## Imported by

- [`src/lib/host_files/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_wiki_content`](#interface-resolve_wiki_content) | function | ×1 | ×2 | Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path. | `src/lib/host_files/wiki_links.py:140-177` |

<a id="interface-resolve_wiki_content"></a>

**`resolve_wiki_content`** · `src/lib/host_files/wiki_links.py:140-177` · function · ×1 files · ×2 uses

```python
def resolve_wiki_content(content: str, source_path: str, roots: Iterable[Path], contains: Callable[[Path], bool]) -> str
```

Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path.
