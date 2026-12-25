# `src/lib/wiki_links.py`

Converts Obsidian-style wiki links and embeds in Markdown into standard links and images the app can open.

Notes written in Obsidian name other files as `[[note]]` or `![[image]]`, which standard Markdown does not know. This looks the named files up in the mounted folders and rewrites the text before it is shown.

Consumes:
- The folders to search and a check that says whether a resolved path may be opened, both handed in by the caller
- The ignore-aware file listing of a mount, which decides what a name can resolve to there

Provides:
- Markdown whose images load through `/api/fileviewer/raw` and whose links carry a `#file:<path>` target
- Fenced code blocks, indented code blocks outside lists and footnotes, and inline code spans come back as written, and names in them cause no walk
- Each mount is walked at most once per note, and only when a name is found neither beside the note nor in an earlier mount

Invariants:
- Embeds are rewritten before plain links, since `![[x]]` also matches the plain link pattern
- Code blocks are split off before inline code is matched, else a stray backtick could pair with one inside a block
- The roots must be iterable repeatedly: a generator would be empty after the first lookup
- The file names of a mount are kept for one call only, so the next call sees new and deleted files

Facts:
- Code is found by patterns, not a Markdown parser: an unclosed fence in a quote or list item runs to the end of the text
- Indented code is recognised only after a blank line or at the start of the text; in a list, footnote or quote, or right after a heading or closing fence, it is still rewritten
- A list or footnote definition is taken to last until an unindented line that follows a blank line and is no list item or footnote
- A fence inside an indented code block opens no fenced block
- Only paths resolved from the note's own folder go through the caller's access check; a file found in a mount is returned without it
- The note's folder wins over the mounts, and an earlier mount over a later one
- The walk can list a folder's subfolders before its own files, so a match higher up replaces one found below the same folder
- A name without a suffix is tried as `.md` first
- Files the listings hide (git-ignored, `node_modules`, LaTeX build output) resolve only from the note's own folder
- An unresolved link becomes a link to `#`; an unresolved embed is left by its own pass and then caught by the link pass, so it ends as `![name](#)`

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/file_walk.py`](file_walk.py.md)
- [`src/lib/mime.py`](mime.py.md)

## Imported by

- [`src/lib/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_wiki_content`](#interface-resolve_wiki_content) | function | ×1 | ×2 | Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path. | `src/lib/wiki_links.py:143-180` |

<a id="interface-resolve_wiki_content"></a>

**`resolve_wiki_content`** · `src/lib/wiki_links.py:143-180` · function · ×1 files · ×2 uses

```python
def resolve_wiki_content(content: str, source_path: str, roots: Iterable[Path], contains: Callable[[Path], bool]) -> str
```

Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path.
