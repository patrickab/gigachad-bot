# `src/frontend/features/editor/useOcrStream.ts`

Streams the LaTeX a model reads from an image into editable text.

Consumes:
- The backend's OCR stream with token, done and error events
- The throttle of the shared assistant chat, so OCR text updates at the assistants' pace

Provides:
- The text so far, a setter for corrections and whether the stream still runs
- A new image or model restarts the stream; clearing the image or unmounting aborts it

Invariants:
- A replaced or unmounted stream changes neither the text nor the streaming flag any more
- Nothing is written after the stream ended, so a correction made then stays

State:
- The output text, local to the hook

Facts:
- A correction made during the stream is lost: the next update writes the whole streamed text again
- An error event is appended to the output as text, while a thrown error ends the stream silently
- The old output stays until the new stream's first token, so callers clear it themselves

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
