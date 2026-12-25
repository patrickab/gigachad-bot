# `src/frontend/features/chat/composer`

The message box of desktop chats and agents: draft text, attachments, drawings, staged text, suggestions and sending.

On the desktop, chats, agent sessions and workbench chats share this one message box and switch its features on or off. It collects what the user wants to send and hands it to its owner, which decides what happens with the message.

Unsent text and chips (labeled pieces of text such as a large paste or a file selection) are stored in the browser under the conversation's key, so they survive a reload unless the browser refuses to store them, and any feature can stage a chip with the key alone (`composerChips.ts`). Attachments and running uploads live only in the open message box and are lost on reload. On send, `ChatInput.tsx` appends the chips to the text and passes it on with the attachments; if the owner rejects the send, everything returns to the box: the text ahead of what was typed meanwhile, chips and attachments after those added meanwhile. Nothing is sent while an upload runs or a question about extracting a PDF's text is open.

## Boundaries

- What happens to a sent message belongs to the owner of the message box, not here
- The drawing pad may only be loaded through its lazy wrapper, or it lands in the start page's download

## Where to change

- Let another feature put text into a conversation's next message: `src/frontend/features/chat/composer/composerChips.ts`
- Change how files are uploaded, replaced or asked about before sending: `src/frontend/features/chat/composer/useDraftAttachments.ts`
- Add an entry to the attach menu: `src/frontend/features/chat/composer/ChatInput.tsx`
- Change how suggestions or an agent's question are picked with the keyboard: `src/frontend/features/chat/composer/CompletionMenu.tsx`
- Change what survives a reload of an unsent message: `src/frontend/features/chat/composer/composerChips.ts`, `src/frontend/features/chat/composer/useComposerDraft.ts`

## Parent

- [`src/frontend/features/chat/`](../chat.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)         | The small pill above the message box that stands for one attachment, with preview, remove and on/off. |
| [`ChatInput.tsx`](composer/ChatInput.tsx.md)                   | The message box of desktop chats and agent threads: text, attachments, staged text chips, suggestions and sending. |
| [`CompletionMenu.tsx`](composer/CompletionMenu.tsx.md)         | The menu above the message box: suggestions while typing, or a choice the typed text filters. |
| [`ComposerControls.tsx`](composer/ComposerControls.tsx.md)     | The message box's two menus: "+" for attaching things and the switches for the chat's tools. |
| [`DrawingAttach.tsx`](composer/DrawingAttach.tsx.md)           | Lets the user draw something for a message, attached as an image or turned into text by OCR first. |
| [`DrawingCanvas.tsx`](composer/DrawingCanvas.tsx.md)           | The drawing pad opened from the message box: pen strokes and eraser, confirmed as an uploaded image. |
| [`LazyDrawingCanvas.ts`](composer/LazyDrawingCanvas.ts.md)     | Loads the drawing pad only when it is opened, keeping it out of the start page's download. |
| [`TextChip.tsx`](composer/TextChip.tsx.md)                     | The pill above the message box for a staged piece of text, which can be peeked at, edited and removed. |
| [`ToolMenuItem.tsx`](composer/ToolMenuItem.tsx.md)             | Rows and section headings of the message box's tool menu, each row a switch. |
| [`composerChips.ts`](composer/composerChips.ts.md)             | Stores labeled pieces of text staged for a conversation's next message, such as a selection or large paste. |
| [`useComposerDraft.ts`](composer/useComposerDraft.ts.md)       | Keeps each conversation's unsent text over a reload, and a saved chat's or agent session's over closing its tab. |
| [`useDraftAttachments.ts`](composer/useDraftAttachments.ts.md) | Manages the attachments of a message not yet sent: uploading, removing, previewing and editing them. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/chat/preview/`](preview.md)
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
| [`ChatInputHandle`](composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/chat/composer/ChatInput.tsx:79-90` |
| [`piDraftKey`](composer/useComposerDraft.ts.md#interface-piDraftKey) | function | ×6 | ×8 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` |
| [`stageChip`](composer/composerChips.ts.md#interface-stageChip) | function | ×3 | ×4 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/chat/composer/composerChips.ts:79-83` |
| [`AttachMenuItem`](composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/chat/composer/ChatInput.tsx:73-77` |
| [`ChatInput`](composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/chat/composer/ChatInput.tsx:92-343` |
| [`CompleteDraft`](composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×2 | ×2 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/chat/composer/CompletionMenu.tsx:29` |
| [`forgetComposerDraft`](composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` |
| [`moveComposerDraft`](composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×2 | ×2 | Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file. | `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` |
| [`tabDraftKey`](composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` |
| [`useComposerDraft`](composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×2 | ×2 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/chat/composer/useComposerDraft.ts:81-93` |
| [`ChatContext`](composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/chat/composer/ChatInput.tsx:66-71` |
| [`ComposerChip`](composer/composerChips.ts.md#interface-ComposerChip) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/composerChips.ts:22-26` |
| [`ComposerCompletion`](composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` |
| [`DraftPicker`](composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:115-120` |
| [`appendComposerDraft`](composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` |
| [`composerDraftText`](composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×1 | ×1 | The message `draftKey`'s composer would send now, without its attachments. | `src/frontend/features/chat/composer/useComposerDraft.ts:71-73` |
| [`newChatDraftKey`](composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |
| [`useComposerChips`](composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/chat/composer/composerChips.ts:126-143` |

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:79-90` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

**`piDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` · function · ×6 files · ×8 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`stageChip`** · `src/frontend/features/chat/composer/composerChips.ts:79-83` · function · ×3 files · ×4 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:73-77` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`ChatInput`** · `src/frontend/features/chat/composer/ChatInput.tsx:92-343` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`CompleteDraft`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:29` · type · ×2 files · ×2 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

**`moveComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` · function · ×2 files · ×2 uses

```ts
export function moveComposerDraft(from: string, to: string): void
```

Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file.

**`tabDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`useComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:81-93` · function · ×2 files · ×2 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, a Pi session), null keeps the text in memory only
- An empty draft removes its key

**`ChatContext`** · `src/frontend/features/chat/composer/ChatInput.tsx:66-71` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

**`ComposerChip`** · `src/frontend/features/chat/composer/composerChips.ts:22-26` · interface · ×1 files · ×1 uses

```ts
export interface ComposerChip
```

**`ComposerCompletion`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`.

**`DraftPicker`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:115-120` · interface · ×1 files · ×1 uses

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

**`appendComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

**`composerDraftText`** · `src/frontend/features/chat/composer/useComposerDraft.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message `draftKey`'s composer would send now, without its attachments.

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`useComposerChips`** · `src/frontend/features/chat/composer/composerChips.ts:126-143` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.
