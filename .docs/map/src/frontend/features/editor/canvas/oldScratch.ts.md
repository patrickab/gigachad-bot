# `src/frontend/features/editor/canvas/oldScratch.ts`

Moves the one unsaved canvas older builds kept in `localStorage` into a stored canvas.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`storeOldScratch`](#interface-storeOldScratch) | function | ×1 | ×1 | Store the old scratch canvas as `Scratch &lt;date>` under the general canvases. | `src/frontend/features/editor/canvas/oldScratch.ts:20-29` |

<a id="interface-storeOldScratch"></a>

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:20-29` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Store the old scratch canvas as `Scratch <date>` under the general canvases.

- It leaves `localStorage` only once the server stored it: a failure, or another tab storing it at the same moment
  under the same name, keeps it for the next start
- A text that is no canvas stays untouched
