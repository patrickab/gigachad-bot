# `src/frontend/features/conversation/composer`

?

## Parent

- [`src/frontend/features/conversation/`](../conversation.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)         | The attachment chips above the message box: the draft's own and those of earlier messages, which can be switched off. |
| [`ChatInput.tsx`](composer/ChatInput.tsx.md)                   | The message box shared by chats and agent threads: draft, attachments, chips, comments, completions and pickers. |
| [`CompletionMenu.tsx`](composer/CompletionMenu.tsx.md)         | The menu above a message draft: suggestions while typing, or a choice the draft filters, with its keyboard handling. |
| [`ComposerControls.tsx`](composer/ComposerControls.tsx.md)     | The composer's "+" menu for attaching, and the panel look its action menus share. |
| [`DrawingAttach.tsx`](composer/DrawingAttach.tsx.md)           | Lets the user draw something for a message, attached as an image or turned into text by OCR first. |
| [`DrawingCanvas.tsx`](composer/DrawingCanvas.tsx.md)           | Full-screen drawing pad of the composer: pen and eraser strokes, confirmed as an uploaded image attachment. |
| [`LazyDrawingCanvas.ts`](composer/LazyDrawingCanvas.ts.md)     | The message box's drawing canvas, loaded when a drawing is first opened. |
| [`TextChip.tsx`](composer/TextChip.tsx.md)                     | One staged text chip of the message box, with its peek and editor. |
| [`composerChips.ts`](composer/composerChips.ts.md)             | Composer chips: labeled text staged above a composer's draft and sent with it. Used by `ChatInput`, `PiComposer` and… |
| [`useComposerDraft.ts`](composer/useComposerDraft.ts.md)       | The composer's unsent text per conversation, persisted in `localStorage` best effort. Used by `ChatInput`. |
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
| [`ChatInputHandle`](composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` |
| [`CompleteDraft`](composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×3 | ×4 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:29` |
| [`AttachMenuItem`](composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` |
| [`ChatInput`](composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:98-358` |
| [`forgetComposerDraft`](composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` |
| [`moveComposerDraft`](composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×2 | ×3 | Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its… | `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` |
| [`tabDraftKey`](composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` |
| [`useComposerDraft`](composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×2 | ×2 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/conversation/composer/useComposerDraft.ts:85-97` |
| [`COMPOSER_MENU_CLASS`](composer/ComposerControls.tsx.md#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 | The panel of a menu in the composer's action row. | `src/frontend/features/conversation/composer/ComposerControls.tsx:12` |
| [`ChatContext`](composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:72-77` |
| [`ComposerChip`](composer/composerChips.ts.md#interface-ComposerChip) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/composerChips.ts:22-26` |
| [`ComposerCompletion`](composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:21-26` |
| [`DraftPicker`](composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:116-121` |
| [`appendComposerDraft`](composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` |
| [`composerDraftText`](composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×1 | ×1 | The message `draftKey`'s composer would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:74-77` |
| [`newChatDraftKey`](composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` |
| [`stageChip`](composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×2 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/conversation/composer/composerChips.ts:79-83` |
| [`useComposerChips`](composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/conversation/composer/composerChips.ts:126-143` |

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:29` · type · ×3 files · ×4 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:98-358` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its file. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:85-97` · function · ×2 files · ×2 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, an agent session), null keeps the text in memory only
- An empty draft removes its key

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:12` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```

The panel of a menu in the composer's action row.

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:72-77` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

**`ComposerChip`** · `src/frontend/features/conversation/composer/composerChips.ts:22-26` · interface · ×1 files · ×1 uses

```ts
export interface ComposerChip
```

**`ComposerCompletion`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:21-26` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`.

**`DraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:116-121` · interface · ×1 files · ×1 uses

```tsx
export interface DraftPicker
```

A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`.

Attributes
----------
label : string
    Accessible name of the menu.
items : (query: string) => PickerItem[]
    Rows matching the draft, best first.

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:74-77` · function · ×1 files · ×1 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message `draftKey`'s composer would send now, without its attachments.

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:79-83` · function · ×1 files · ×2 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

**`useComposerChips`** · `src/frontend/features/conversation/composer/composerChips.ts:126-143` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.
