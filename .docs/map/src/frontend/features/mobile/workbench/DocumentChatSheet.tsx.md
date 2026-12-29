# `src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`

The agent chat about a workbench document on the phone, as a panel under the document's view.

It continues the same agent thread the desktop's workbench uses for that file or LaTeX project. The first message carries a line that tells the agent which file it is about.

Consumes:
- The link between a document and its chat thread, shared with the desktop
- The rule for when the line naming the file is owed: without an earlier user message or after the file moved

Provides:
- Draft and live thread survive closing the panel, because it stays mounted while hidden

Invariants:
- No thread is opened before the user first opens the panel

Facts:
- A command does not carry the file line, and then the line stays owed for the next message
- The line counts as sent through the send callback that comes with the rewritten text, so only a message that carried it marks it sent

## Directory

- [`src/frontend/features/mobile/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../../hooks/useDocumentChat.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentChatSheet`](#interface-DocumentChatSheet) | function | ×1 | ×1 |  | `src/frontend/features/mobile/workbench/DocumentChatSheet.tsx:27-66` |

<a id="interface-DocumentChatSheet"></a>

**`DocumentChatSheet`** · `src/frontend/features/mobile/workbench/DocumentChatSheet.tsx:27-66` · function · ×1 files · ×1 uses

```tsx
export function DocumentChatSheet({ chatKey, namedLead, isOpen, hasOpened, onClose }: DocumentChatSheetProps)
```
