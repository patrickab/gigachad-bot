# `src/frontend/features/mobile/sessions/SessionActions.tsx`

The actions on one session as the rows of a bottom sheet: pin, archive and delete an agent session (sessions list and…

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../thread/ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionActions`](#interface-SessionActions) | function | ×2 | ×2 |  | `src/frontend/features/mobile/sessions/SessionActions.tsx:25-86` |
| [`ChatActions`](#interface-ChatActions) | function | ×1 | ×1 | Deleting a chat takes its branches along, as on the desktop. | `src/frontend/features/mobile/sessions/SessionActions.tsx:14-23` |

<a id="interface-SessionActions"></a>

**`SessionActions`** · `src/frontend/features/mobile/sessions/SessionActions.tsx:25-86` · function · ×2 files · ×2 uses

```tsx
export function SessionActions({ row, onDone, onGone }: {
  row: SessionRow
  onDone: () => void
  /** The session left the list: archived or deleted. */
  onGone?: () => void
})
```

<a id="interface-ChatActions"></a>

**`ChatActions`** · `src/frontend/features/mobile/sessions/SessionActions.tsx:14-23` · function · ×1 files · ×1 uses

```tsx
export function ChatActions({ historyFile, onGone }: { historyFile: string; onGone: () => void })
```

Deleting a chat takes its branches along, as on the desktop.
