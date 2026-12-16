# `src/frontend/features/pi/HeldSession.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/chat/ComposerDock.tsx`](../chat/ComposerDock.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/useSessionFile.ts`](useSessionFile.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HELD_REFUSALS`](#interface-HELD_REFUSALS) | constant | ×1 | ×1 | Why pi-host did not open a session another Pi process holds: `held` before a take-over was asked, the others after. | `src/frontend/features/pi/HeldSession.tsx:16` |
| [`HeldRefusal`](#interface-HeldRefusal) | type | ×1 | ×2 |  | `src/frontend/features/pi/HeldSession.tsx:17` |
| [`HeldSession`](#interface-HeldSession) | function | ×1 | ×1 | A session another Pi process holds, read-only: its file's transcript, followed, over a disabled composer that offers to… | `src/frontend/features/pi/HeldSession.tsx:30-80` |

<a id="interface-HELD_REFUSALS"></a>

**`HELD_REFUSALS`** · `src/frontend/features/pi/HeldSession.tsx:16` · constant · ×1 files · ×1 uses

```tsx
export const HELD_REFUSALS
```

Why pi-host did not open a session another Pi process holds: `held` before a take-over was asked, the others after.

<a id="interface-HeldRefusal"></a>

**`HeldRefusal`** · `src/frontend/features/pi/HeldSession.tsx:17` · type · ×1 files · ×2 uses

```tsx
export type HeldRefusal
```

<a id="interface-HeldSession"></a>

**`HeldSession`** · `src/frontend/features/pi/HeldSession.tsx:30-80` · function · ×1 files · ×1 uses

```tsx
export function HeldSession({ sessionId, cwd, repo, topBar, refusal, opening, onOpenHere }: {
  sessionId: string
  cwd: string
  repo: string
  /** The tab's top bar. */
  topBar: ReactNode
  /** Why the last resume or "Open here" was refused. */
  refusal: HeldRefusal
  /** A retry is on its way. */
  opening: boolean
  onOpenHere: () => void
})
```

A session another Pi process holds, read-only: its file's transcript, followed, over a disabled composer that offers
to open it here, which ends that process when it is idle.
