# `src/frontend/components/ui/InlineConfirm.tsx`

One-line yes/no question shown in place of a dialog, e.g. before deleting a row.

Consumes:
- The app's stack of Escape handlers, joined while not busy

Provides:
- Takes focus when it appears or its question changes, so Enter and Escape answer at once
- Both answers are locked while the confirmed action runs

Facts:
- Enter is handled on the whole line, so Enter with the No button focused also answers yes; Space or a click answers no

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](../../features/chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InlineConfirm`](#interface-InlineConfirm) | function | ×4 | ×5 | One-line yes/no question: Enter answers yes, Escape no, both answers are also buttons. | `src/frontend/components/ui/InlineConfirm.tsx:9-30` |

<a id="interface-InlineConfirm"></a>

**`InlineConfirm`** · `src/frontend/components/ui/InlineConfirm.tsx:9-30` · function · ×4 files · ×5 uses

```tsx
export function InlineConfirm({ question, busy, onYes, onNo }: {
  question: string
  busy?: boolean
  onYes: () => void
  onNo: () => void
})
```

One-line yes/no question: Enter answers yes, Escape no, both answers are also buttons.
