# `src/frontend/features/conversation/composer/ChatInput.tsx`

The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers.

Consumes:
- The draft, attachment, chip and comment stores, keyed by the conversation's draft key
- The owner's `onSend`, which answers which parts it leaves out and the outcome of the send

Provides:
- A send empties the composer except for the parts left out; a send refused later puts the draft back ahead of what was typed meanwhile
- A handle through which the owner adds attachments and files, changes the text and focuses the box
- Tells an owner that asks for it of each stored attachment the user takes out of the draft, e.g. to delete its upload

Facts:
- The draft's displayed `text` can lag typing by a frame: submitting and dictation read the whole draft through `readText`
- While a picker is set, typed text is written at once, since the picker's next key acts on the rows that text leaves, and no completions are requested
- The editor is handed every draft change through its `show`, beside its `value` prop
- With `storeVideo`, file drop is taken in the capture phase, before the editor would read the files into the draft; paste goes through the editor's `onPaste`
- While the backend is unreachable, sending is blocked and pasted or dropped images and videos are ignored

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
- [`src/frontend/features/pi/ThreadView.tsx`](../../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:109-119` |
| [`AttachMenuItem`](#interface-AttachMenuItem) | interface | ×3 | ×3 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:103-107` |
| [`SendOutcome`](#interface-SendOutcome) | type | ×3 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:42` |
| [`ChatInput`](#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:123-396` |
| [`ComposerMessage`](#interface-ComposerMessage) | interface | ×2 | ×2 | A submitted draft. | `src/frontend/features/conversation/composer/ChatInput.tsx:29-40` |
| [`SendAnswer`](#interface-SendAnswer) | interface | ×2 | ×3 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:44-49` |
| [`ChatContext`](#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:96-101` |

<a id="interface-ChatInputHandle"></a>

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:109-119` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

<a id="interface-AttachMenuItem"></a>

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:103-107` · interface · ×3 files · ×3 uses

```tsx
export interface AttachMenuItem
```

<a id="interface-SendOutcome"></a>

**`SendOutcome`** · `src/frontend/features/conversation/composer/ChatInput.tsx:42` · type · ×3 files · ×9 uses

```tsx
export type SendOutcome
```

<a id="interface-ChatInput"></a>

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:123-396` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

<a id="interface-ComposerMessage"></a>

**`ComposerMessage`** · `src/frontend/features/conversation/composer/ChatInput.tsx:29-40` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerMessage
```

A submitted draft.

<a id="interface-SendAnswer"></a>

**`SendAnswer`** · `src/frontend/features/conversation/composer/ChatInput.tsx:44-49` · interface · ×2 files · ×3 uses

```tsx
export interface SendAnswer
```

<a id="interface-ChatContext"></a>

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:96-101` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.
