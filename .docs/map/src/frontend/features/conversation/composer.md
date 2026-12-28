# `src/frontend/features/conversation/composer`

?

## Parent

- [`src/frontend/features/conversation/`](../conversation.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)         | The attachment chips above the message box: the draft's own and those of earlier messages, which can be taken out of… |
| [`ChatInput.tsx`](composer/ChatInput.tsx.md)                   | The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers. |
| [`CompletionMenu.tsx`](composer/CompletionMenu.tsx.md)         | The menu above a message draft: suggestions while typing, or a choice the draft filters, with its keyboard handling. |
| [`ComposerControls.tsx`](composer/ComposerControls.tsx.md)     | The composer's "+" menu, and the panel look its action menus share. |
| [`DrawingAttach.tsx`](composer/DrawingAttach.tsx.md)           | The composer's drawing dialog: a confirmed drawing becomes an attachment, or markdown read from it by the OCR panel. |
| [`DrawingCanvas.tsx`](composer/DrawingCanvas.tsx.md)           | The composer's drawing pad: pen and eraser strokes, confirmed as an uploaded image. A failed confirm says why and keeps… |
| [`LazyDrawingCanvas.ts`](composer/LazyDrawingCanvas.ts.md)     | The message box's drawing canvas, loaded on demand to keep it out of the start page's bundle. |
| [`TextChip.tsx`](composer/TextChip.tsx.md)                     | One staged text of the message box as a chip: hovering its label peeks at the text, a click edits it. |
| [`composerChips.ts`](composer/composerChips.ts.md)             | Composer chips: labeled text staged above a conversation's draft and appended to its next message, e.g. a file… |
| [`draftStore.ts`](composer/draftStore.ts.md)                   | Stores for what a composer holds unsent, one value per conversation, kept in `localStorage` and shared by every browser… |
| [`useComposerDraft.ts`](composer/useComposerDraft.ts.md)       | What a conversation's composer holds unsent, by draft key: its text, and what moves or goes together with it (chips,… |
| [`useDraftAttachments.ts`](composer/useDraftAttachments.ts.md) | Keeps the files a composer sends along: uploads, references and previews, stored with the conversation's draft. |

## Imports from

- [`src/frontend/components/content/passages/`](../../components/content/passages.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/conversation/`](../conversation.md)
- [`src/frontend/features/conversation/preview/`](preview.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:103-113` |
| [`CompleteDraft`](composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×3 | ×4 |  | `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` |
| [`SendOutcome`](composer/ChatInput.tsx.md#interface-SendOutcome) | type | ×3 | ×8 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:40` |
| [`AttachMenuItem`](composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:97-101` |
| [`ChatInput`](composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:117-376` |
| [`ComposerMessage`](composer/ChatInput.tsx.md#interface-ComposerMessage) | interface | ×2 | ×2 | A submitted draft. | `src/frontend/features/conversation/composer/ChatInput.tsx:29-38` |
| [`SendAnswer`](composer/ChatInput.tsx.md#interface-SendAnswer) | interface | ×2 | ×3 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:42-47` |
| [`composerDraftText`](composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×2 | ×2 | The message the composer of `draftKey` would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:53-56` |
| [`forgetComposerDraft`](composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the text, chips, attachments and comments of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` |
| [`moveComposerDraft`](composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×2 | ×3 | Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are… | `src/frontend/features/conversation/composer/useComposerDraft.ts:43-50` |
| [`tabDraftKey`](composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` |
| [`COMPOSER_MENU_CLASS`](composer/ComposerControls.tsx.md#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ComposerControls.tsx:11` |
| [`ChatContext`](composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:90-95` |
| [`ComposerCompletion`](composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` |
| [`DraftPicker`](composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown instead of suggestions. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` |
| [`appendComposerDraft`](composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` |
| [`newChatDraftKey`](composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab. | `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` |
| [`stageChip`](composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×1 | Stage a chip after those already waiting in the composer of `draftKey`, which need not be open. | `src/frontend/features/conversation/composer/composerChips.ts:42-44` |
| [`stagedChips`](composer/composerChips.ts.md#interface-stagedChips) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/composerChips.ts:46-48` |
| [`useComposerDraft`](composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×1 | ×1 | The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts. | `src/frontend/features/conversation/composer/useComposerDraft.ts:59-65` |

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:103-113` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` · type · ×3 files · ×4 uses

```tsx
export type CompleteDraft
```

**`SendOutcome`** · `src/frontend/features/conversation/composer/ChatInput.tsx:40` · type · ×3 files · ×8 uses

```tsx
export type SendOutcome
```

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:97-101` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:117-376` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`ComposerMessage`** · `src/frontend/features/conversation/composer/ChatInput.tsx:29-38` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerMessage
```

A submitted draft.

**`SendAnswer`** · `src/frontend/features/conversation/composer/ChatInput.tsx:42-47` · interface · ×2 files · ×3 uses

```tsx
export interface SendAnswer
```

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:53-56` · function · ×2 files · ×2 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message the composer of `draftKey` would send now, without its attachments.

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the text, chips, attachments and comments of `draftKey`.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:43-50` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:90-95` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

**`ComposerCompletion`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`.

**`DraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` · interface · ×1 files · ×1 uses

```tsx
export interface DraftPicker
```

A choice the draft filters, shown instead of suggestions.

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab.

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function stageChip(draftKey: string, { label, text }: { label: string; text: string }): void
```

Stage a chip after those already waiting in the composer of `draftKey`, which need not be open.

**`stagedChips`** · `src/frontend/features/conversation/composer/composerChips.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function stagedChips(draftKey: string): readonly ComposerChip[]
```

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:59-65` · function · ×1 files · ×1 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts.
