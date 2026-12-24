# `src/lib/wiki_links.py`

Converts Obsidian-style wiki links and embeds in Markdown into standard links and images the app can open.

Notes written in Obsidian name other files as `[[note]]` or `![[image]]`, which standard Markdown does not know. This looks the named files up in the mounted folders and rewrites the text before it is shown.

Consumes:
- The folders to search and a check that says whether a resolved path may be opened, both handed in by the caller

Provides:
- Markdown whose images load through `/api/fileviewer/raw` and whose links carry a `#file:<path>` target

Invariants:
- Embeds are rewritten before plain links, since `![[x]]` also matches the plain link pattern
- The roots must be iterable repeatedly: a generator would be empty after the first lookup

Facts:
- A name not found beside the note walks every root completely, once per candidate name and per link, `node_modules` and other ignored folders included
- The link pattern also matches code such as a shell script's `[[ ... ]]` tests, each of which then costs such a search
- Only paths resolved from the note's own folder go through the caller's access check; a file found by searching a root is returned without it
- The note's folder wins over the roots, and within a root the first hit of a recursive search is taken
- A name without a suffix is tried as `.md` first
- A name containing glob characters breaks the recursive search
- An unresolved link becomes a link to `#`; an unresolved embed is left by its own pass and then caught by the link pass, so it ends as `![name](#)`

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
