# `src/frontend/features/editor/useOcrStream.ts`

Streams the LaTeX a model reads from an image into editable text.

Consumes:
- The backend's OCR stream with token, done and error events
- The update pacing of the assistant chats, so the text appears at their pace

Provides:
- The text so far, a setter for corrections and whether the stream still runs
- A new image or model restarts the stream; clearing the image or unmounting aborts it

Invariants:
- A stream that was replaced or unmounted must not change the text or the running state any more

State:
- The output text and whether the stream has ended, local to the hook

Facts:
- A correction made during the stream is lost: the next update writes the whole streamed text again
- An error event and a thrown error become the last line of the output, so callers cannot tell a failure from recognized text; an abort adds nothing
- A stream that closes without `done` or an error counts as complete
- The old output stays until the new stream's first text, so callers clear it themselves

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/AssistantChat.tsx`](../../components/content/AssistantChat.tsx.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/answerSegments.ts`](../../lib/answerSegments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOcrStream`](#interface-useOcrStream) | function | ×1 | ×1 | Stream the LaTeX OCR of `image` with `model` into `output`. | `src/frontend/features/editor/useOcrStream.ts:21-67` |

<a id="interface-useOcrStream"></a>

**`useOcrStream`** · `src/frontend/features/editor/useOcrStream.ts:21-67` · function · ×1 files · ×1 uses

```ts
export function useOcrStream(image: string | null, model: string)
```

Stream the LaTeX OCR of `image` with `model` into `output`.

- A new image or model restarts the stream, the effect cleanup aborts the running one (also on unmount)
- `streaming` holds while there is an image and its stream has not ended
- `output` leaves out a reasoning model's `<thought>` blocks
- Callers may edit `output` with `setOutput`, text still arriving overwrites it, an ended stream no longer does
