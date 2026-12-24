# `packages/memory-store/ts/repo_map/pages/render.ts`

Turns a directory's overview into markdown, shown to a writer whose overview was based on an outdated version.

When two agents write the same directory's overview, the later one is refused and has to see the newer text. This file renders that text for the agents' map tools.

Consumes:
- A directory and its overview, already read; a whole directory page fits too

Provides:
- Markdown with the directory as title, the overview's version, author, time and text, and every stale reason with its path
- A directory without overview is shown as having none written yet

Invariants:
- Pure: no file access

Facts:
- The overview's version is printed because a writer has to name it as the base of the next version
- A page's files and child directories are not shown, even when a whole page is passed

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
