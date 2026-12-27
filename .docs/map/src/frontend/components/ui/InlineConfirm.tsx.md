# `src/frontend/components/ui/InlineConfirm.tsx`

One-line yes/no question shown in place of a dialog, e.g. before deleting a row.

Consumes:
- The app's stack of Escape handlers, joined while not busy

Provides:
- Takes focus when it appears or its question changes, so Enter and Escape answer at once
- Both answers are locked while the confirmed action runs

Facts:
- Enter confirms only while the question itself has the focus; on a focused Yes or No the button's own click answers

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../../features/navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../../features/sign-in/SignInControl.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](../../features/store/LibraryDetail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InlineConfirm`](#interface-InlineConfirm) | function | ×8 | ×10 | One-line yes/no question: Enter on the question answers yes, Escape no, both answers are also buttons. | `src/frontend/components/ui/InlineConfirm.tsx:12-34` |

<a id="interface-InlineConfirm"></a>

**`InlineConfirm`** · `src/frontend/components/ui/InlineConfirm.tsx:12-34` · function · ×8 files · ×10 uses

```tsx
export function InlineConfirm({ question, busy, onYes, onNo }: {
  question: string
  busy?: boolean
  onYes: () => void
  onNo: () => void
})
```

One-line yes/no question: Enter on the question answers yes, Escape no, both answers are also buttons.
