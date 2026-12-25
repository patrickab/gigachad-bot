# `src/frontend/features/chat/composer/ChatInput.tsx`

The message box of desktop chats and agent threads: text, attachments, staged text chips, suggestions and sending.

Used by chat tabs, agent tabs and workbench chats, which switch features on and off through its props. It collects what the user wants to send and hands it over; what happens with the message is the owner's concern.

Consumes:
- A conversation key, under which unsent text and chips are kept
- Optional suggestion source with a note line under its suggestions, picker, video storage and file filter from the owner

Provides:
- The user's message with its attachments, on send
- A report to the owner of each edit the user types into the draft, not of text set from outside
- A handle other features use to add files or stored attachments, change the text or focus the box

Invariants:
- A send that settles `false` or rejects puts text, chips and attachments back: the text ahead of anything typed meanwhile, chips and attachments after those added meanwhile
- An open picker or suggestion menu gets every key before the editor
- Nothing is sent while an upload runs or a PDF's extraction question is open

State:
- Text and chips by conversation key outside the component; attachments only in this component

Facts:
- Paste and drop are handled in the capture phase, before the editor's own handling
- While the backend is down pasted and dropped files are ignored and sending is paused, with a note above the text; files added through the handle still try to upload
- Only the first pasted image is attached, and a large pasted text becomes a chip
- Files can be dropped only where the owner stores videos

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/Composer.tsx`](../../../components/ui/Composer.tsx.md)
- [`src/frontend/components/ui/ComposerEditor.tsx`](../../../components/ui/ComposerEditor.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/chat/composer/AttachmentChip.tsx`](AttachmentChip.tsx.md)
- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](CompletionMenu.tsx.md)
- [`src/frontend/features/chat/composer/ComposerControls.tsx`](ComposerControls.tsx.md)
- [`src/frontend/features/chat/composer/DrawingAttach.tsx`](DrawingAttach.tsx.md)
- [`src/frontend/features/chat/composer/TextChip.tsx`](TextChip.tsx.md)
- [`src/frontend/features/chat/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](useComposerDraft.ts.md)
- [`src/frontend/features/chat/composer/useDraftAttachments.ts`](useDraftAttachments.ts.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](../preview/AttachmentPreview.tsx.md)
- [`src/frontend/hooks/useConnectionState.ts`](../../../hooks/useConnectionState.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../ChatContainer.tsx.md)
- [`src/frontend/features/chat/attachToComposer.ts`](../attachToComposer.ts.md)
- [`src/frontend/features/chat/composer/ComposerControls.tsx`](ComposerControls.tsx.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../useProjectDocuments.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/chat/composer/ChatInput.tsx:83-94` |
| [`AttachMenuItem`](#interface-AttachMenuItem) | interface | ×3 | ×3 |  | `src/frontend/features/chat/composer/ChatInput.tsx:77-81` |
| [`ChatInput`](#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/chat/composer/ChatInput.tsx:96-350` |
| [`ChatContext`](#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/chat/composer/ChatInput.tsx:70-75` |

<a id="interface-ChatInputHandle"></a>

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:83-94` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

<a id="interface-AttachMenuItem"></a>

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:77-81` · interface · ×3 files · ×3 uses

```tsx
export interface AttachMenuItem
```

<a id="interface-ChatInput"></a>

**`ChatInput`** · `src/frontend/features/chat/composer/ChatInput.tsx:96-350` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

<a id="interface-ChatContext"></a>

**`ChatContext`** · `src/frontend/features/chat/composer/ChatInput.tsx:70-75` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.
