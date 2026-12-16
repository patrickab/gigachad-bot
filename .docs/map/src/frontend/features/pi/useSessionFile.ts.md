# `src/frontend/features/pi/useSessionFile.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/piSocket.ts`](piSocket.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/pi/HeldSession.tsx`](HeldSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionFile`](#interface-useSessionFile) | function | ×1 | ×1 | The transcript of session `sessionId` as its file holds it, null until the first read, following the file as it grows. | `src/frontend/features/pi/useSessionFile.ts:16-57` |

<a id="interface-useSessionFile"></a>

**`useSessionFile`** · `src/frontend/features/pi/useSessionFile.ts:16-57` · function · ×1 files · ×1 uses

```ts
export function useSessionFile(sessionId: string): { transcript: Transcript | null; error: string }
```

The transcript of session `sessionId` as its file holds it, null until the first read, following the file as it grows.
