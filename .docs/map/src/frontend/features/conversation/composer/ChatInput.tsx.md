# `src/frontend/features/conversation/composer/ChatInput.tsx`

The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers.

Consumes:
- The draft, attachment, chip and comment stores, keyed by the conversation's draft key
- The owner's `onSend`, which answers which parts it leaves out and the outcome of the send

Provides:
- A send empties the composer except for the parts left out; a refused send puts the draft back

Facts:
- File drop is taken in the capture phase, before the editor would read the files into the draft; paste is too, through the editor's `onPaste`

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/content/passages/CommentTray.tsx`](../../../components/content/passages/CommentTray.tsx.md)
- [`src/frontend/components/content/passages/commentStore.ts`](../../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](../../../components/content/passages/passage.ts.md)
- [`src/frontend/components/ui/Composer.tsx`](../../../components/ui/Composer.tsx.md)
- [`src/frontend/components/ui/ComposerEditor.tsx`](../../../components/ui/ComposerEditor.tsx.md)
- [`src/frontend/components/ui/ComposerMicButton.tsx`](../../../components/ui/ComposerMicButton.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](CompletionMenu.tsx.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](ComposerControls.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](DrawingAttach.tsx.md)
- [`src/frontend/features/conversation/composer/TextChip.tsx`](TextChip.tsx.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](useComposerDraft.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](useDraftAttachments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../preview/AttachmentPreview.tsx.md)
- [`src/frontend/hooks/useConnectionState.ts`](../../../hooks/useConnectionState.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/attachToComposer.ts`](../../chat/attachToComposer.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../chat/useProjectDocuments.ts.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](ComposerControls.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` |
| [`AttachMenuItem`](#interface-AttachMenuItem) | interface | ×3 | ×3 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` |
| [`ChatInput`](#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:98-358` |
| [`ChatContext`](#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:72-77` |

<a id="interface-ChatInputHandle"></a>

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

<a id="interface-AttachMenuItem"></a>

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` · interface · ×3 files · ×3 uses

```tsx
export interface AttachMenuItem
```

<a id="interface-ChatInput"></a>

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:98-358` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

<a id="interface-ChatContext"></a>

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:72-77` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.
