# `src/frontend/lib/pointer.ts`

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`trackPointer`](#interface-trackPointer) | function | ×2 | ×2 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… | `src/frontend/lib/pointer.ts:2-18` |

<a id="interface-trackPointer"></a>

**`trackPointer`** · `src/frontend/lib/pointer.ts:2-18` · function · ×2 files · ×2 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel.
