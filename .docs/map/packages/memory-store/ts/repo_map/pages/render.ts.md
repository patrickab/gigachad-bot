# `packages/memory-store/ts/repo_map/pages/render.ts`

Turns a directory's overview into markdown; agents see it when their overview write names an outdated base.

Consumes:
- The directory path and overview of a page that was already read

Provides:
- Markdown with the overview, its version, author and time, and its stale reasons; a directory without overview says that a first write names no base

Invariants:
- Pure: no file access

Facts:
- The directory's files and subdirectories are not shown here; the map views render those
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
