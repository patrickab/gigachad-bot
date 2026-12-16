# `src/lib/wiki_links.py`

Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/mime.py`](mime.py.md)

## Imported by

- [`src/lib/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_wiki_content`](#interface-resolve_wiki_content) | function | ×1 | ×2 | Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path. | `src/lib/wiki_links.py:38-74` |

<a id="interface-resolve_wiki_content"></a>

**`resolve_wiki_content`** · `src/lib/wiki_links.py:38-74` · function · ×1 files · ×2 uses

```python
def resolve_wiki_content(content: str, source_path: str, roots: Iterable[Path], contains: Callable[[Path], bool]) -> str
```

Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path.
