# `src/frontend/features/pi/useUnmergedConfirmation.tsx`

Asks before a session with unmerged work is archived or deleted, and saves what its editors hold unsaved.

The session lists and a document's chat call it before they remove a session, which ends the session's open editors.

Consumes:
- The shared warning about a session's unmerged work and the confirm dialog
- The open editors registered under the thread's id (`features/editor/openDocuments`)

Provides:
- A promise of the user's answer, true without unmerged work, and the dialog element to render
- A true answer comes only after the session's editors are saved; when one cannot be, the promise rejects with a message instead

Invariants:
- The dialog is rendered where it stays mounted while the list that asked closes

Facts:
- A new question answers a pending one with no
- Focus returns to where it was after the answer
- The editors are saved also when there was nothing to ask, and not when the user says no

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)

## Imported by

- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUnmergedConfirmation`](#interface-useUnmergedConfirmation) | function | ×2 | ×2 |  | `src/frontend/features/pi/useUnmergedConfirmation.tsx:17-58` |

<a id="interface-useUnmergedConfirmation"></a>

**`useUnmergedConfirmation`** · `src/frontend/features/pi/useUnmergedConfirmation.tsx:17-58` · function · ×2 files · ×2 uses

```tsx
export function useUnmergedConfirmation(): {
  /**
   * True at once without unmerged work, else the user's answer. `onAsk` runs before the question shows.
   * A true answer comes once the session's open editors are saved, and rejects when one could not be.
   */
  confirmRemoval: (threadId: string, title: string, action: Removal, onAsk?: () => void) => Promise<boolean>
  dialog: ReactNode
}
```
