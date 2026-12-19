# `ts/pages/render.ts`

Renders a directory page as compact markdown for agents and the CLI.

Pure, no I/O.

Consumes:
- Page shapes (ts/types.ts)
- noteLines, stateMarker (ts/notes/render.ts)

Provides:
- renderPage(page)

Invariants:
- A noted file shows its note where an un-noted file shows its header comment
- The overview section shows version, author, time and stale reasons; an absent overview says none was written

## Directory

- [`ts/pages/`](../pages.md)

## Imports

- [`ts/notes/render.ts`](../notes/render.ts.md)
- [`ts/notes/types.ts`](../notes/types.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderPage`](#interface-renderPage) | function | ×1 | ×0 | The page as markdown: title, overview, files with headers, child directories; empty sections left out. | `ts/pages/render.ts:61-67` |

<a id="interface-renderPage"></a>

**`renderPage`** · `ts/pages/render.ts:61-67` · function · ×1 files · ×0 uses

```ts
export function renderPage(page: Page): string
```

The page as markdown: title, overview, files with headers, child directories; empty sections left out.
