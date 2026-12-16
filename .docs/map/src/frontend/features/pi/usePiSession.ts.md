# `src/frontend/features/pi/usePiSession.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiSession`](#interface-usePiSession) | function | ×1 | ×1 | Hold session `sessionId` attached while mounted (`liveSession.ts`), seen while its tab is: its state and commands. | `src/frontend/features/pi/usePiSession.ts:10-43` |
| [`usePiTranscript`](#interface-usePiTranscript) | function | ×1 | ×8 | The session's transcript as `select` reads it. | `src/frontend/features/pi/usePiSession.ts:46-48` |

<a id="interface-usePiSession"></a>

**`usePiSession`** · `src/frontend/features/pi/usePiSession.ts:10-43` · function · ×1 files · ×1 uses

```ts
export function usePiSession(sessionId: string, onOpenFile: (path: string) => void)
```

Hold session `sessionId` attached while mounted (`liveSession.ts`), seen while its tab is: its state and commands.

<a id="interface-usePiTranscript"></a>

**`usePiTranscript`** · `src/frontend/features/pi/usePiSession.ts:46-48` · function · ×1 files · ×8 uses

```ts
export function usePiTranscript<T = Transcript>(sessionId: string, select?: (transcript: Transcript) => T): T
```

The session's transcript as `select` reads it.
