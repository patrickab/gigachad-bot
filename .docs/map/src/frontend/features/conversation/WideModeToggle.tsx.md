# `src/frontend/features/conversation/WideModeToggle.tsx`

?

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/features/navigation/TopBarSlots.tsx`](../navigation/TopBarSlots.tsx.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WideModeToggle`](#interface-WideModeToggle) | function | ×1 | ×1 | The top bar's wide mode toggle of a conversation column (a chat, a Pi tab), shown on hover or focus. Nothing where the… | `src/frontend/features/conversation/WideModeToggle.tsx:5-18` |

<a id="interface-WideModeToggle"></a>

**`WideModeToggle`** · `src/frontend/features/conversation/WideModeToggle.tsx:5-18` · function · ×1 files · ×1 uses

```tsx
export function WideModeToggle({ wide, onToggle }: { wide: boolean; onToggle: () => void })
```

The top bar's wide mode toggle of a conversation column (a chat, a Pi tab), shown on hover or focus. Nothing where the bar has no `wideToggle` slot.
