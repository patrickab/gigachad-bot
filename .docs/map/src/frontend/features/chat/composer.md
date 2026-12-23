# `src/frontend/features/chat/composer`

?

## Parent

- [`src/frontend/features/chat/`](../chat.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)         | ? |
| [`ChatInput.tsx`](composer/ChatInput.tsx.md)                   | The chat composer (chat tab, Pi tab, workbench chats): draft editor, attachments, staged chips, completions and… |
| [`CompletionMenu.tsx`](composer/CompletionMenu.tsx.md)         | The menu above a composer's draft and its keyboard state: suggestions while typing (`useCompletions`) or a choice the… |
| [`ComposerControls.tsx`](composer/ComposerControls.tsx.md)     | ? |
| [`DrawingAttach.tsx`](composer/DrawingAttach.tsx.md)           | The drawing attach dialog: a confirmed drawing becomes a chat attachment, or goes to the OCR panel as an image. |
| [`DrawingCanvas.tsx`](composer/DrawingCanvas.tsx.md)           | Full-screen drawing pad of the composer: pen and eraser strokes, confirmed as an uploaded image attachment. |
| [`LazyDrawingCanvas.ts`](composer/LazyDrawingCanvas.ts.md)     | ? |
| [`TextChip.tsx`](composer/TextChip.tsx.md)                     | ? |
| [`ToolMenuItem.tsx`](composer/ToolMenuItem.tsx.md)             | ? |
| [`composerChips.ts`](composer/composerChips.ts.md)             | Composer chips: labeled text staged above a composer's draft and sent with it. Used by `ChatInput`, `PiComposer` and… |
| [`useComposerDraft.ts`](composer/useComposerDraft.ts.md)       | The composer's unsent text per conversation, persisted in `localStorage` best effort. Used by `ChatInput`. |
| [`useDraftAttachments.ts`](composer/useDraftAttachments.ts.md) | The composer's draft attachments: uploads in flight, intake of files and references, removal and preview. |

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
| [`ChatInputHandle`](composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×6 | ×7 |  | `src/frontend/features/chat/composer/ChatInput.tsx:79-86` |
| [`CompleteDraft`](composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×3 | ×3 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/chat/composer/CompletionMenu.tsx:29` |
| [`piDraftKey`](composer/useComposerDraft.ts.md#interface-piDraftKey) | function | ×3 | ×3 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` |
| [`AttachMenuItem`](composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/chat/composer/ChatInput.tsx:73-77` |
| [`ChatInput`](composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/chat/composer/ChatInput.tsx:88-337` |
| [`forgetComposerDraft`](composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-48` |
| [`newChatDraftKey`](composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×2 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |
| [`ChatContext`](composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/chat/composer/ChatInput.tsx:66-71` |
| [`ComposerCompletion`](composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` |
| [`DraftPicker`](composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:115-120` |
| [`stageChip`](composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×2 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/chat/composer/composerChips.ts:79-83` |
| [`useComposerChips`](composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/chat/composer/composerChips.ts:113-130` |
| [`useComposerDraft`](composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×1 | ×1 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/chat/composer/useComposerDraft.ts:56-68` |

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:79-86` · interface · ×6 files · ×7 uses

```tsx
export interface ChatInputHandle
```

**`CompleteDraft`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:29` · type · ×3 files · ×3 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

**`piDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` · function · ×3 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:73-77` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`ChatInput`** · `src/frontend/features/chat/composer/ChatInput.tsx:88-337` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-48` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×2 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`ChatContext`** · `src/frontend/features/chat/composer/ChatInput.tsx:66-71` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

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

**`stageChip`** · `src/frontend/features/chat/composer/composerChips.ts:79-83` · function · ×1 files · ×2 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

**`useComposerChips`** · `src/frontend/features/chat/composer/composerChips.ts:113-130` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.

**`useComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:56-68` · function · ×1 files · ×1 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, a Pi session), null keeps the text in memory only
- An empty draft removes its key
