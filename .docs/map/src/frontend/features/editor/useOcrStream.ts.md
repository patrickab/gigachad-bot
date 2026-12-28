# `src/frontend/features/editor/useOcrStream.ts`

Streams the LaTeX a model reads from an image into editable text.

Consumes:
- The backend's OCR stream with token, done and error events
- The update pacing of the chat turn module, so the text appears at the pace of the side assistants

Provides:
- The text so far, a setter for corrections, whether the stream still runs and why it failed
- A new image or model restarts the stream; clearing the image or unmounting aborts it
- A `stop` that aborts the running stream and marks it ended, so the text no longer changes by itself

Invariants:
- A stream that was stopped, replaced or unmounted must not change the text, the error or the running state any more

State:
- The output text, whether the stream has ended and its error, local to the hook

Facts:
- A correction made during the stream is lost: the next update writes the whole streamed text again
- An error event, a thrown error and a stream that closes without `done` set the error, and the text keeps what arrived before; an abort sets none
- The old output stays until the new stream's first text, so callers clear it themselves

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/answerSegments.ts`](../../lib/answerSegments.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOcrStream`](#interface-useOcrStream) | function | ×1 | ×1 | Stream the LaTeX OCR of `image` with `model` into `output`; a new image or model restarts it. | `src/frontend/features/editor/useOcrStream.ts:21-83` |

<a id="interface-useOcrStream"></a>

**`useOcrStream`** · `src/frontend/features/editor/useOcrStream.ts:21-83` · function · ×1 files · ×1 uses

```ts
export function useOcrStream(image: string | null, model: string)
```

Stream the LaTeX OCR of `image` with `model` into `output`; a new image or model restarts it.

- `error` says why the stream failed or was cut off, `output` then holds the text up to there
- Text still arriving overwrites edits made with `setOutput`
- `stop` ends the stream, after which `output` no longer changes by itself
