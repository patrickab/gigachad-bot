# `src/frontend/features/editor/useOcrStream.ts`

Streams the LaTeX OCR of an image with a model; a new image or model restarts it, unmount aborts it.

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOcrStream`](#interface-useOcrStream) | function | ×1 | ×1 | Stream the LaTeX OCR of `image` with `model` into `output`. | `src/frontend/features/editor/useOcrStream.ts:15-52` |

<a id="interface-useOcrStream"></a>

**`useOcrStream`** · `src/frontend/features/editor/useOcrStream.ts:15-52` · function · ×1 files · ×1 uses

```ts
export function useOcrStream(image: string | null, model: string)
```

Stream the LaTeX OCR of `image` with `model` into `output`.

- A new image or model restarts the stream, the effect cleanup aborts the running one (also on unmount)
- `streaming` holds while there is an image and its stream has not ended
- Callers may edit `output` with `setOutput`, a later token overwrites it with the streamed text
