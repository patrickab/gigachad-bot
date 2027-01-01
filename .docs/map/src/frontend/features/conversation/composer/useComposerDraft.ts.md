# `src/frontend/features/conversation/composer/useComposerDraft.ts`

Keeps the message box's unsent text and moves or drops it with its chips, attachments and comments.

A draft key names one conversation's unsent content: by the chat's history file once it has one, before that by its tab.

Consumes:
- The stores of staged chips, draft attachments and passage comments
- The draft store's typed write, which tells subscribers once per frame

Provides:
- The draft keys of new and saved chats
- The unsent text of a draft to read and change, and appending to it without subscribing
- For the message box: a displayed text that follows typing once per frame, a read of all typed text, and a callback that shows every change in its editor
- A typed change that turns the draft blank or stops it being so reaches subscribers at once
- Whether a draft holds text other than spaces, without rendering on every keystroke
- Forgetting or moving a draft covers text, chips, attachments and comments; moved content goes behind what the target holds
- The message text a composer would send now, chips and comments included, attachments not

Invariants:
- A new kind of unsent content has to be added to both forgetting and moving a draft
- The `showText` callback passed to the hook must be stable, as it drives the subscription

State:
- Text in `localStorage` under `gigachad:draft:<draftKey>`; a null draft key keeps it in memory

Facts:
- The displayed text alone cannot keep an editor current: it stays the same when a change takes back what was typed since the last frame, or a draft moves to the key in the same render, hence `showText`
- Moving can drop attachments the target's message box cannot send

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/content/passages/commentStore.ts`](../../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](../../../components/content/passages/passage.ts.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/conversation/composer/draftStore.ts`](draftStore.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](useDraftAttachments.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../chat/useChatPersistence.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](../../navigation/useDeleteChat.ts.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../../pi/projectThread.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`forgetComposerDraft`](#interface-forgetComposerDraft) | function | ×3 | ×3 | Drop the text, chips, attachments and comments of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:33-38` |
| [`tabDraftKey`](#interface-tabDraftKey) | function | ×3 | ×4 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:28-30` |
| [`appendComposerDraft`](#interface-appendComposerDraft) | function | ×2 | ×2 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:40-42` |
| [`composerDraftText`](#interface-composerDraftText) | function | ×2 | ×2 | The message the composer of `draftKey` would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:60-63` |
| [`moveComposerDraft`](#interface-moveComposerDraft) | function | ×2 | ×3 | Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are… | `src/frontend/features/conversation/composer/useComposerDraft.ts:50-57` |
| [`newChatDraftKey`](#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab. | `src/frontend/features/conversation/composer/useComposerDraft.ts:23-25` |
| [`updateComposerDraft`](#interface-updateComposerDraft) | function | ×1 | ×1 | Change the text of `draftKey` without following it, as `useComposerDraft` does. | `src/frontend/features/conversation/composer/useComposerDraft.ts:45-47` |
| [`useComposerDraft`](#interface-useComposerDraft) | function | ×1 | ×1 | The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts. | `src/frontend/features/conversation/composer/useComposerDraft.ts:86-104` |
| [`useHasDraftText`](#interface-useHasDraftText) | function | ×1 | ×1 | Whether the composer of `draftKey` holds text; unlike `useComposerDraft` it does not render on every keystroke. | `src/frontend/features/conversation/composer/useComposerDraft.ts:66-68` |
| [`ComposerDraft`](#interface-ComposerDraft) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:70-78` |

<a id="interface-forgetComposerDraft"></a>

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:33-38` · function · ×3 files · ×3 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the text, chips, attachments and comments of `draftKey`.

<a id="interface-tabDraftKey"></a>

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:28-30` · function · ×3 files · ×4 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

<a id="interface-appendComposerDraft"></a>

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:40-42` · function · ×2 files · ×2 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

<a id="interface-composerDraftText"></a>

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:60-63` · function · ×2 files · ×2 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message the composer of `draftKey` would send now, without its attachments.

<a id="interface-moveComposerDraft"></a>

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:50-57` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

<a id="interface-newChatDraftKey"></a>

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:23-25` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab.

<a id="interface-updateComposerDraft"></a>

**`updateComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function updateComposerDraft(draftKey: string, update: (draft: string) => string): void
```

Change the text of `draftKey` without following it, as `useComposerDraft` does.

<a id="interface-useComposerDraft"></a>

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:86-104` · function · ×1 files · ×1 uses

```ts
export function useComposerDraft(draftKey: string | null, showText: (text: string) => void): ComposerDraft
```

The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts.

`showText` (a stable function) hands every change to the editor: `text` stays the same, and so says nothing, when a
change takes back what was typed since the last frame.

<a id="interface-useHasDraftText"></a>

**`useHasDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function useHasDraftText(draftKey: string): boolean
```

Whether the composer of `draftKey` holds text; unlike `useComposerDraft` it does not render on every keystroke.

<a id="interface-ComposerDraft"></a>

**`ComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:70-78` · interface · ×0 files · ×0 uses

```ts
export interface ComposerDraft
```
