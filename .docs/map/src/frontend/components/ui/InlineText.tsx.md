# `src/frontend/components/ui/InlineText.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](../../features/pi/BrainstormCards.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InlineText`](#interface-InlineText) | function | ×1 | ×3 | Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. | `src/frontend/components/ui/InlineText.tsx:29-135` |

<a id="interface-InlineText"></a>

**`InlineText`** · `src/frontend/components/ui/InlineText.tsx:29-135` · function · ×1 files · ×3 uses

```tsx
export function InlineText({ value, label, multiline, renderValue, startEditing, withReason, onSave, onDone, className }: InlineTextProps)
```

Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels.
