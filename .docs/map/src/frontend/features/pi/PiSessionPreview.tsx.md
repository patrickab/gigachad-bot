# `src/frontend/features/pi/PiSessionPreview.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiSessionPreview`](#interface-PiSessionPreview) | function | ×1 | ×1 | A picker preview of a session that need not be open: its last turns read from the session file, shown like its tab. | `src/frontend/features/pi/PiSessionPreview.tsx:56-62` |
| [`prefetchPiSessionPreviews`](#interface-prefetchPiSessionPreviews) | function | ×1 | ×1 | Read the previews of the `PREFETCH_COUNT` most recently used of `sessions` (newest first) ahead, while the browser… | `src/frontend/features/pi/PiSessionPreview.tsx:33-41` |

<a id="interface-PiSessionPreview"></a>

**`PiSessionPreview`** · `src/frontend/features/pi/PiSessionPreview.tsx:56-62` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPreview({ session }: { session: PiSessionInfo })
```

A picker preview of a session that need not be open: its last turns read from the session file, shown like its tab.

- The turn cards keep their normal size and the card width stored app-wide (`useColumnWidth`), centered in the window
- Nothing attaches and nothing streams; the picker's preview window gives the background
- Reads go through one cache per file version, `prefetchPiSessionPreviews` fills it ahead for the recent sessions

<a id="interface-prefetchPiSessionPreviews"></a>

**`prefetchPiSessionPreviews`** · `src/frontend/features/pi/PiSessionPreview.tsx:33-41` · function · ×1 files · ×1 uses

```tsx
export function prefetchPiSessionPreviews(sessions: readonly PiSessionInfo[]): () => void
```

Read the previews of the `PREFETCH_COUNT` most recently used of `sessions` (newest first) ahead, while the browser idles.
A running session's is left out: its file changes with every refresh, so its preview loads when shown.
