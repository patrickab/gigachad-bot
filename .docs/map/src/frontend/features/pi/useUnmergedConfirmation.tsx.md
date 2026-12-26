# `src/frontend/features/pi/useUnmergedConfirmation.tsx`

Asks before a session with unmerged work is archived or deleted, for every desktop list that does so; the phone asks in…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUnmergedConfirmation`](#interface-useUnmergedConfirmation) | function | ×4 | ×4 |  | `src/frontend/features/pi/useUnmergedConfirmation.tsx:12-45` |

<a id="interface-useUnmergedConfirmation"></a>

**`useUnmergedConfirmation`** · `src/frontend/features/pi/useUnmergedConfirmation.tsx:12-45` · function · ×4 files · ×4 uses

```tsx
export function useUnmergedConfirmation(): {
  /** Whether to archive or delete the thread: true at once without unmerged work, else the user's answer. `onAsk` runs before the question shows. */
  confirmRemoval: (threadId: string, title: string, action: Removal, onAsk?: () => void) => Promise<boolean>
  dialog: ReactNode
}
```
