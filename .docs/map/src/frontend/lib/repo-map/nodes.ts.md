# `src/frontend/lib/repo-map/nodes.ts`

What the app and the repo-map explorer share of a map's nodes: ids, states and their colours, escaping, an order that…

## Directory

- [`src/frontend/lib/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/lib/repo-map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client/sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../../../../packages/memory-store/ts/repo_map/visualize/graph.ts.md)
- [`src/frontend/features/pi/repo-map/RepoCanvas.tsx`](../../features/pi/repo-map/RepoCanvas.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](../../features/pi/repo-map/RepoNodePage.tsx.md)
- [`src/frontend/features/pi/repo-map/nodePageMarkdown.ts`](../../features/pi/repo-map/nodePageMarkdown.ts.md)
- [`src/frontend/lib/repo-map/canvas-lib.ts`](canvas-lib.ts.md)
- [`src/frontend/lib/repo-map/canvas.ts`](canvas.ts.md)
- [`src/frontend/lib/repo-map/palette-lib.ts`](palette-lib.ts.md)
- [`src/frontend/lib/repo-map/sidebar-lib.ts`](sidebar-lib.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`STATE_LABELS`](#interface-STATE_LABELS) | constant | ×6 | ×10 |  | `src/frontend/lib/repo-map/nodes.ts:37-42` |
| [`ROOT_ID`](#interface-ROOT_ID) | constant | ×5 | ×9 |  | `src/frontend/lib/repo-map/nodes.ts:6` |
| [`escapeHtml`](#interface-escapeHtml) | function | ×5 | ×35 | Safe as HTML text and as a quoted attribute value. | `src/frontend/lib/repo-map/nodes.ts:53-55` |
| [`STATE_COLORS`](#interface-STATE_COLORS) | constant | ×4 | ×7 |  | `src/frontend/lib/repo-map/nodes.ts:30-35` |
| [`STATE_ORDER`](#interface-STATE_ORDER) | constant | ×4 | ×7 | What needs attention first. | `src/frontend/lib/repo-map/nodes.ts:28` |
| [`directoryId`](#interface-directoryId) | function | ×4 | ×14 |  | `src/frontend/lib/repo-map/nodes.ts:8-10` |
| [`parentId`](#interface-parentId) | function | ×3 | ×3 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `src/frontend/lib/repo-map/nodes.ts:13-18` |
| [`ancestorIds`](#interface-ancestorIds) | function | ×2 | ×3 | The directories above `id`, outermost first; [] for the root. | `src/frontend/lib/repo-map/nodes.ts:21-25` |
| [`compareCodeUnits`](#interface-compareCodeUnits) | function | ×2 | ×4 | Orders two strings by their code units: -1, 0 or 1. | `src/frontend/lib/repo-map/nodes.ts:58-61` |

<a id="interface-STATE_LABELS"></a>

**`STATE_LABELS`** · `src/frontend/lib/repo-map/nodes.ts:37-42` · constant · ×6 files · ×10 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

<a id="interface-ROOT_ID"></a>

**`ROOT_ID`** · `src/frontend/lib/repo-map/nodes.ts:6` · constant · ×5 files · ×9 uses

```ts
export const ROOT_ID
```

<a id="interface-escapeHtml"></a>

**`escapeHtml`** · `src/frontend/lib/repo-map/nodes.ts:53-55` · function · ×5 files · ×35 uses

```ts
export function escapeHtml(value: string): string
```

Safe as HTML text and as a quoted attribute value.

<a id="interface-STATE_COLORS"></a>

**`STATE_COLORS`** · `src/frontend/lib/repo-map/nodes.ts:30-35` · constant · ×4 files · ×7 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

<a id="interface-STATE_ORDER"></a>

**`STATE_ORDER`** · `src/frontend/lib/repo-map/nodes.ts:28` · constant · ×4 files · ×7 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

What needs attention first.

<a id="interface-directoryId"></a>

**`directoryId`** · `src/frontend/lib/repo-map/nodes.ts:8-10` · function · ×4 files · ×14 uses

```ts
export function directoryId(directoryPath: string): string
```

<a id="interface-parentId"></a>

**`parentId`** · `src/frontend/lib/repo-map/nodes.ts:13-18` · function · ×3 files · ×3 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

<a id="interface-ancestorIds"></a>

**`ancestorIds`** · `src/frontend/lib/repo-map/nodes.ts:21-25` · function · ×2 files · ×3 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories above `id`, outermost first; [] for the root.

<a id="interface-compareCodeUnits"></a>

**`compareCodeUnits`** · `src/frontend/lib/repo-map/nodes.ts:58-61` · function · ×2 files · ×4 uses

```ts
export function compareCodeUnits(left: string, right: string): number
```

Orders two strings by their code units: -1, 0 or 1.
