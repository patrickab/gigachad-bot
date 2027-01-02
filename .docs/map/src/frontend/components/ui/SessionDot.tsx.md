# `src/frontend/components/ui/SessionDot.tsx`

The dot of a session's state, the same wherever a session or its work shows: a pulsing dot for what goes on, a still…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](StatusDot.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](../../features/factory/panel/planGraph/StateDot.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/ThreadAgents.tsx`](../../features/threads/ThreadAgents.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../features/threads/threadSessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionDot`](#interface-SessionDot) | function | ×8 | ×14 | Every dot takes the same room, so that titles line up. `className` may give it another size. | `src/frontend/components/ui/SessionDot.tsx:20-34` |
| [`SessionState`](#interface-SessionState) | type | ×3 | ×3 | What a session asks of the user: `needsYou` to act, `done` to look, the others nothing. | `src/frontend/components/ui/SessionDot.tsx:7` |

<a id="interface-SessionDot"></a>

**`SessionDot`** · `src/frontend/components/ui/SessionDot.tsx:20-34` · function · ×8 files · ×14 uses

```tsx
export function SessionDot({ state, label, share = 0, className }: {
  state: SessionState
  /** What exactly goes on, for a screen reader and the tooltip; absent where text beside the dot says it. */
  label?: string
  /** Progress of a merge from 0 to 1, drawn as an arc around the dot. */
  share?: number
  className?: string
})
```

Every dot takes the same room, so that titles line up. `className` may give it another size.

<a id="interface-SessionState"></a>

**`SessionState`** · `src/frontend/components/ui/SessionDot.tsx:7` · type · ×3 files · ×3 uses

```tsx
export type SessionState
```

What a session asks of the user: `needsYou` to act, `done` to look, the others nothing.
