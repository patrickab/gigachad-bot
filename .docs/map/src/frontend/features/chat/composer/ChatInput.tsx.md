# `src/frontend/features/chat/composer/ChatInput.tsx`

The chat composer (chat tab, Pi tab, workbench chats): draft editor, attachments, staged chips, completions and…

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](#interface-ChatInputHandle) | interface | ×6 | ×7 |  | `src/frontend/features/chat/composer/ChatInput.tsx:79-86` |
| [`AttachMenuItem`](#interface-AttachMenuItem) | interface | ×3 | ×3 |  | `src/frontend/features/chat/composer/ChatInput.tsx:73-77` |
| [`ChatInput`](#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/chat/composer/ChatInput.tsx:88-337` |
| [`ChatContext`](#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/chat/composer/ChatInput.tsx:66-71` |

<a id="interface-ChatInputHandle"></a>

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:79-86` · interface · ×6 files · ×7 uses

```tsx
export interface ChatInputHandle
```

<a id="interface-AttachMenuItem"></a>

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:73-77` · interface · ×3 files · ×3 uses

```tsx
export interface AttachMenuItem
```

<a id="interface-ChatInput"></a>

**`ChatInput`** · `src/frontend/features/chat/composer/ChatInput.tsx:88-337` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

<a id="interface-ChatContext"></a>

**`ChatContext`** · `src/frontend/features/chat/composer/ChatInput.tsx:66-71` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.
