# `src/frontend/features/conversation/composer`

The message box of chats and agent threads: unsent drafts, attachments, chips, suggestions and drawings.

Chats and agent threads share this one box, so writing to a model or an agent works the same way in both. What is typed and attached but not yet sent is kept per conversation, under a draft key, in the browser's localStorage.

Other parts of the app can stage a chip, a labeled text appended to the next message, for a composer that need not be open. Sending hands the draft to the owner's `onSend`, which answers which parts it leaves out and how the send went: the box empties except for those parts, and a refused send puts the draft back (ChatInput.tsx). Running uploads live only in the mounted box and are lost when it unmounts, and every way of attaching must keep attachment names unique, since chips, removal and preview tell them apart by name (useDraftAttachments.ts).

## Where to change

- Add a way to attach a file, or change uploads and PDF handling: `src/frontend/features/conversation/composer/ChatInput.tsx`, `src/frontend/features/conversation/composer/useDraftAttachments.ts`
- Change how unsent drafts are kept, moved between conversations or dropped: `src/frontend/features/conversation/composer/draftStore.ts`, `src/frontend/features/conversation/composer/useComposerDraft.ts`
- Put text from elsewhere in the app into the next message: `src/frontend/features/conversation/composer/composerChips.ts`
- Change suggestions while typing or a choice the draft filters: `src/frontend/features/conversation/composer/CompletionMenu.tsx`

## Parent

- [`src/frontend/features/conversation/`](../conversation.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)         | Chips above the message box for the attachments of the draft and of earlier messages. |
| [`ChatInput.tsx`](composer/ChatInput.tsx.md)                   | The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers. |
| [`CompletionMenu.tsx`](composer/CompletionMenu.tsx.md)         | The menu above a message draft: suggestions while typing, or a choice the draft filters, with its keyboard handling. |
| [`ComposerControls.tsx`](composer/ComposerControls.tsx.md)     | The message box's "+" menu for adding attachments, and the panel look its menus share. |
| [`DrawingAttach.tsx`](composer/DrawingAttach.tsx.md)           | The message box's drawing dialog, which attaches a drawing as an image or as text read from it by OCR. |
| [`DrawingCanvas.tsx`](composer/DrawingCanvas.tsx.md)           | Drawing pad of the message box, whose pen strokes are uploaded as an image on confirm. |
| [`LazyDrawingCanvas.ts`](composer/LazyDrawingCanvas.ts.md)     | Loads the message box's drawing pad on demand, keeping it out of the start page's bundle. |
| [`TextChip.tsx`](composer/TextChip.tsx.md)                     | Chip for one staged text of the message box: hover to peek at it, click to edit it. |
| [`composerChips.ts`](composer/composerChips.ts.md)             | Holds the labelled texts, such as large pastes, staged above the message box for the next message. |
| [`draftStore.ts`](composer/draftStore.ts.md)                   | Builds the stores that keep the message box's unsent content per conversation across reloads and browser tabs. |
| [`useComposerDraft.ts`](composer/useComposerDraft.ts.md)       | Keeps the message box's unsent text and moves or drops it with its chips, attachments and comments. |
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
- [`src/frontend/features/navigation/`](../navigation.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/session-page/`](../pi/session-page.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×8 | ×10 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:107-117` |
| [`CompleteDraft`](composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×3 | ×4 |  | `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` |
| [`SendOutcome`](composer/ChatInput.tsx.md#interface-SendOutcome) | type | ×3 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:42` |
| [`forgetComposerDraft`](composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×3 | ×3 | Drop the text, chips, attachments and comments of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` |
| [`tabDraftKey`](composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×3 | ×4 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` |
| [`AttachMenuItem`](composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:101-105` |
| [`ChatInput`](composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:121-381` |
| [`ComposerMessage`](composer/ChatInput.tsx.md#interface-ComposerMessage) | interface | ×2 | ×2 | A submitted draft. | `src/frontend/features/conversation/composer/ChatInput.tsx:29-40` |
| [`SendAnswer`](composer/ChatInput.tsx.md#interface-SendAnswer) | interface | ×2 | ×3 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:44-49` |
| [`appendComposerDraft`](composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×2 | ×2 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` |
| [`composerDraftText`](composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×2 | ×2 | The message the composer of `draftKey` would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:58-61` |
| [`moveComposerDraft`](composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×2 | ×3 | Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are… | `src/frontend/features/conversation/composer/useComposerDraft.ts:48-55` |
| [`stagedChips`](composer/composerChips.ts.md#interface-stagedChips) | function | ×2 | ×3 |  | `src/frontend/features/conversation/composer/composerChips.ts:45-47` |
| [`COMPOSER_MENU_CLASS`](composer/ComposerControls.tsx.md#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ComposerControls.tsx:11` |
| [`ChatContext`](composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:94-99` |
| [`ComposerChip`](composer/composerChips.ts.md#interface-ComposerChip) | interface | ×1 | ×3 |  | `src/frontend/features/conversation/composer/composerChips.ts:6-10` |
| [`ComposerCompletion`](composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` |
| [`DraftPicker`](composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown instead of suggestions. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` |
| [`newChatDraftKey`](composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab. | `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` |
| [`stageChip`](composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×1 | Stage a chip after those already waiting in the composer of `draftKey`, which need not be open. | `src/frontend/features/conversation/composer/composerChips.ts:41-43` |
| [`updateComposerDraft`](composer/useComposerDraft.ts.md#interface-updateComposerDraft) | function | ×1 | ×1 | Change the text of `draftKey` without following it, as `useComposerDraft` does. | `src/frontend/features/conversation/composer/useComposerDraft.ts:43-45` |
| [`useComposerChips`](composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of the composer of `draftKey`, null keeps them in memory only. | `src/frontend/features/conversation/composer/composerChips.ts:74-85` |
| [`useComposerDraft`](composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×1 | ×1 | The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts. | `src/frontend/features/conversation/composer/useComposerDraft.ts:64-70` |

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:107-117` · interface · ×8 files · ×10 uses

```tsx
export interface ChatInputHandle
```

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` · type · ×3 files · ×4 uses

```tsx
export type CompleteDraft
```

**`SendOutcome`** · `src/frontend/features/conversation/composer/ChatInput.tsx:42` · type · ×3 files · ×9 uses

```tsx
export type SendOutcome
```

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` · function · ×3 files · ×3 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the text, chips, attachments and comments of `draftKey`.

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` · function · ×3 files · ×4 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:101-105` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:121-381` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`ComposerMessage`** · `src/frontend/features/conversation/composer/ChatInput.tsx:29-40` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerMessage
```

A submitted draft.

**`SendAnswer`** · `src/frontend/features/conversation/composer/ChatInput.tsx:44-49` · interface · ×2 files · ×3 uses

```tsx
export interface SendAnswer
```

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:58-61` · function · ×2 files · ×2 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message the composer of `draftKey` would send now, without its attachments.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:48-55` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`stagedChips`** · `src/frontend/features/conversation/composer/composerChips.ts:45-47` · function · ×2 files · ×3 uses

```ts
export function stagedChips(draftKey: string): readonly ComposerChip[]
```

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:94-99` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

**`ComposerChip`** · `src/frontend/features/conversation/composer/composerChips.ts:6-10` · interface · ×1 files · ×3 uses

```ts
export interface ComposerChip
```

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

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab.

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function stageChip(draftKey: string, { label, text }: { label: string; text: string }): void
```

Stage a chip after those already waiting in the composer of `draftKey`, which need not be open.

**`updateComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function updateComposerDraft(draftKey: string, update: (draft: string) => string): void
```

Change the text of `draftKey` without following it, as `useComposerDraft` does.

**`useComposerChips`** · `src/frontend/features/conversation/composer/composerChips.ts:74-85` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(draftKey: string | null)
```

The chips of the composer of `draftKey`, null keeps them in memory only.

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:64-70` · function · ×1 files · ×1 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts.
