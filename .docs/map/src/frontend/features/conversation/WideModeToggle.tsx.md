# `src/frontend/features/conversation/WideModeToggle.tsx`

The top bar button that switches a conversation between its set column width and the full pane width.

Consumes:
- The top bar's wide-toggle slot, into which the button is placed

Provides:
- Reports the click only; the conversation column or its caller holds the wide state

Facts:
- Nothing shows where the top bar has no such slot
- The button is invisible until hovered or focused

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WideModeToggle`](#interface-WideModeToggle) | function | ×1 | ×1 | The top bar's wide mode toggle of a conversation column (a chat, a Pi tab), shown on hover or focus. Nothing where the… | `src/frontend/features/conversation/WideModeToggle.tsx:9-22` |

<a id="interface-WideModeToggle"></a>

**`WideModeToggle`** · `src/frontend/features/conversation/WideModeToggle.tsx:9-22` · function · ×1 files · ×1 uses

```tsx
export function WideModeToggle({ wide, onToggle }: { wide: boolean; onToggle: () => void })
```

The top bar's wide mode toggle of a conversation column (a chat, a Pi tab), shown on hover or focus. Nothing where the bar has no `wideToggle` slot.
