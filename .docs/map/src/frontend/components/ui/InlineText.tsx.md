# `src/frontend/components/ui/InlineText.tsx`

Text the user edits in place: click to edit, Enter or leaving saves, Escape cancels.

Consumes:
- The shared list editing rule of the chat UI package for new lines in multi-line text

Provides:
- After a confirmed change editing ends once the save reports success; otherwise the typed text stays in the editor
- An optional reason line saved together with the text
- A signal when a click or Enter opens the editor, not for one that starts open, so a caller can keep what the shown value belonged to
- Links, buttons and text selection inside a rendered value keep working without opening the editor

Invariants:
- The save callback must resolve to false on failure, never reject: a rejection leaves the editor locked as saving

State:
- Draft, reason, saving flag and the value the editor was opened with, local until editing ends

Facts:
- Unchanged means equal to the value the editor was opened with, not to the current one: the value can change under an open editor, and leaving it untouched must not save the older text
- An unchanged text closes without saving, dropping a reason typed for it
- Moving focus between the text and its reason line does not save
- Escape is kept from the React key handlers of the elements around it; the app's stack of Escape handlers runs earlier and takes the key first while a layer is active

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](../../features/zettelkasten/Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InlineText`](#interface-InlineText) | function | ×3 | ×6 | Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. | `src/frontend/components/ui/InlineText.tsx:30-139` |

<a id="interface-InlineText"></a>

**`InlineText`** · `src/frontend/components/ui/InlineText.tsx:30-139` · function · ×3 files · ×6 uses

```tsx
export function InlineText({ value, label, multiline, renderValue, startEditing, onOpen, withReason, onSave, onDone, className }: InlineTextProps)
```

Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels.
