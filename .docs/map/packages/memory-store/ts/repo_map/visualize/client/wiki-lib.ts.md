# `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`

The wiki panel's pure logic: the HTML of a node's page (contract explorer-api `NodePage`) and of the stand-in the panel…

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](wiki.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EMPTY_PAGE_HTML`](#interface-EMPTY_PAGE_HTML) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:30` |
| [`PageContext`](#interface-PageContext) | interface | ×1 | ×1 | What the page HTML needs besides the page: the markdown renderer and the graph's nodes, which decide the links. | `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:22-25` |
| [`pageHtml`](#interface-pageHtml) | function | ×1 | ×2 | The page HTML of a node as the store answered it at detail full. | `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:38-40` |
| [`pendingPageHtml`](#interface-pendingPageHtml) | function | ×1 | ×3 | The stand-in for a node's page from what its graph node holds, with a line saying the page loads or why it failed. | `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:43-49` |
| [`MarkdownRenderer`](#interface-MarkdownRenderer) | type | ×0 | ×0 | Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize. | `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:19` |
| [`PagePending`](#interface-PagePending) | type | ×0 | ×0 | Why the stand-in shows instead of the page: its load still runs, or it failed with this message. | `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:28` |

<a id="interface-EMPTY_PAGE_HTML"></a>

**`EMPTY_PAGE_HTML`** · `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:30` · constant · ×1 files · ×1 uses

```ts
export const EMPTY_PAGE_HTML
```

<a id="interface-PageContext"></a>

**`PageContext`** · `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:22-25` · interface · ×1 files · ×1 uses

```ts
export interface PageContext
```

What the page HTML needs besides the page: the markdown renderer and the graph's nodes, which decide the links.

<a id="interface-pageHtml"></a>

**`pageHtml`** · `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:38-40` · function · ×1 files · ×2 uses

```ts
export function pageHtml(page: NodePage, context: PageContext): string
```

The page HTML of a node as the store answered it at detail full.

<a id="interface-pendingPageHtml"></a>

**`pendingPageHtml`** · `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:43-49` · function · ×1 files · ×3 uses

```ts
export function pendingPageHtml(node: MapNode, pending: PagePending, context: PageContext): string
```

The stand-in for a node's page from what its graph node holds, with a line saying the page loads or why it failed.

<a id="interface-MarkdownRenderer"></a>

**`MarkdownRenderer`** · `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:19` · type · ×0 files · ×0 uses

```ts
export type MarkdownRenderer
```

Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize.

<a id="interface-PagePending"></a>

**`PagePending`** · `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts:28` · type · ×0 files · ×0 uses

```ts
export type PagePending
```

Why the stand-in shows instead of the page: its load still runs, or it failed with this message.
