# `src/frontend/features/editor/canvas/oldScratch.ts`

Moves the unsaved scratch canvas that older builds kept in the browser into a stored canvas.

Consumes:
- `localStorage` key `scratch-canvas-doc`
- Creation of a document on the server

Provides:
- A scratch canvas with content is stored as `Scratch <date>.canvas`

Invariants:
- The browser copy is removed only after the server stored it and if it is unchanged

Facts:
- A canvas without content is removed without being stored; unreadable text stays and the error is logged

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
| [`storeOldScratch`](#interface-storeOldScratch) | function | ×1 | ×1 | Stores it as `Scratch &lt;date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses… | `src/frontend/features/editor/canvas/oldScratch.ts:14-23` |

<a id="interface-storeOldScratch"></a>

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:14-23` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Stores it as `Scratch <date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses stays.
