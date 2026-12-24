# `packages/memory-store/ts/repo_map/pages/render.ts`

Turns a directory's page into compact markdown; agents see it when their overview write names an outdated base.

Consumes:
- A directory page that was already read
- The note text and state markers of the note renderer, so both outputs look the same

Provides:
- Markdown with the overview and its stale reasons, the files and the subdirectories; empty file and directory sections are left out

Invariants:
- Pure: no file access

Facts:
- A file with a note shows the note in place of its header comment; only a file without one shows the header
- The overview's version is printed because a writer has to name it as the base of the next version

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderPage`](#interface-renderPage) | function | ×1 | ×0 | The page as markdown: title, overview, files with headers, child directories; empty sections left out. | `packages/memory-store/ts/repo_map/pages/render.ts:61-67` |

<a id="interface-renderPage"></a>

**`renderPage`** · `packages/memory-store/ts/repo_map/pages/render.ts:61-67` · function · ×1 files · ×0 uses

```ts
export function renderPage(page: Page): string
```

The page as markdown: title, overview, files with headers, child directories; empty sections left out.
