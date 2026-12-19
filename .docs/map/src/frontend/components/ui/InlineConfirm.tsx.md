# `src/frontend/components/ui/InlineConfirm.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](../../features/chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](../../features/pi/BrainstormCards.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](../../features/pi/DecideInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InlineConfirm`](#interface-InlineConfirm) | function | ×6 | ×7 | One-line yes/no question: Enter answers yes, Escape no, both answers are also buttons. | `src/frontend/components/ui/InlineConfirm.tsx:9-30` |

<a id="interface-InlineConfirm"></a>

**`InlineConfirm`** · `src/frontend/components/ui/InlineConfirm.tsx:9-30` · function · ×6 files · ×7 uses

```tsx
export function InlineConfirm({ question, busy, onYes, onNo }: {
  question: string
  busy?: boolean
  onYes: () => void
  onNo: () => void
})
```

One-line yes/no question: Enter answers yes, Escape no, both answers are also buttons.
