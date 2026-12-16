# `src/frontend/lib/ambientCanvas.ts`

The canvas the app background draws on, for windows that show the same picture (`AmbientCopy`).

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/ui/AmbientCopy.tsx`](../components/ui/AmbientCopy.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`getAmbientCanvas`](#interface-getAmbientCanvas) | function | ×1 | ×1 |  | `src/frontend/lib/ambientCanvas.ts:15-17` |
| [`setAmbientCanvas`](#interface-setAmbientCanvas) | function | ×1 | ×2 |  | `src/frontend/lib/ambientCanvas.ts:10-13` |
| [`subscribeAmbientCanvas`](#interface-subscribeAmbientCanvas) | function | ×1 | ×1 |  | `src/frontend/lib/ambientCanvas.ts:19-22` |

<a id="interface-getAmbientCanvas"></a>

**`getAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function getAmbientCanvas(): HTMLCanvasElement | null
```

<a id="interface-setAmbientCanvas"></a>

**`setAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:10-13` · function · ×1 files · ×2 uses

```ts
export function setAmbientCanvas(next: HTMLCanvasElement | null): void
```

<a id="interface-subscribeAmbientCanvas"></a>

**`subscribeAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:19-22` · function · ×1 files · ×1 uses

```ts
export function subscribeAmbientCanvas(listener: () => void): () => void
```
