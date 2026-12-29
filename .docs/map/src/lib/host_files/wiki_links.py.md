# `src/lib/host_files/wiki_links.py`

Rewrites Obsidian-style embeds, wiki links and relative images in markdown to point at mounted files.

Consumes:
- The listed files below the roots (`walk_files`) and the caller's check of which resolved paths are admitted

Provides:
- `resolve_wiki_content`: image embeds and relative images become `/api/fileviewer/raw` URLs, other links and embeds `#file:` links
- A link with no target becomes `#`, an embed with none stays as written
- A name is looked up beside the note first, then in the first root that lists it, a file before namesakes in its subfolders

Facts:
- Fenced, indented and inline code stays unchanged, except indented text in a list or footnote
- Embeds are rewritten before links, because the link pattern also matches inside `![[x]]`
- A rewrite pattern's numbered groups must come before the appended code-span pattern, as the replacers read them by number
- The `contains` check applies to files found beside the note and to relative images, not to matches from the roots' file lists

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
