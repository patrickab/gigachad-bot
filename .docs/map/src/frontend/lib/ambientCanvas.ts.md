# `src/frontend/lib/ambientCanvas.ts`

Shares the canvas of the app's animated background with windows that show the same picture

The background owns the canvas and registers it here; copies elsewhere in the app read it. Readers subscribe because the background replaces its canvas after losing its graphics context.

Provides:
- The current background canvas, or null while there is none, and a notice whenever it is replaced

Invariants:
- Only the background may set the canvas

State:
- One module-level canvas reference and its listeners, for the whole page

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/store.ts`](store.ts.md)

## Imported by

- [`src/frontend/components/ui/AmbientCopy.tsx`](../components/ui/AmbientCopy.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ambientCanvas`](#interface-ambientCanvas) | constant | ×2 | ×3 |  | `src/frontend/lib/ambientCanvas.ts:4` |

<a id="interface-ambientCanvas"></a>

**`ambientCanvas`** · `src/frontend/lib/ambientCanvas.ts:4` · constant · ×2 files · ×3 uses

```ts
export const ambientCanvas
```
