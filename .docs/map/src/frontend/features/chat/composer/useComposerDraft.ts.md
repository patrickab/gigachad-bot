# `src/frontend/features/chat/composer/useComposerDraft.ts`

Keeps each conversation's unsent text over a reload, and a saved chat's or agent session's over closing its tab.

Consumes:
- A key naming the conversation: a chat's history file, a tab's new chat or an agent session

Provides:
- The draft text, the same in every message box with the same key and in other browser tabs
- The key forms for new chats and agent sessions
- Dropping a conversation's draft together with its staged chips

Invariants:
- Typing never depends on the browser storage accepting the write, else the text box would snap back

State:
- `localStorage` under `gigachad:draft:<key>`, in memory for this tab when storage refuses

Facts:
- An empty draft removes its key
- A null key keeps the text in the component only

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/features/chat/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../useChatPersistence.ts.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piDraftKey`](#interface-piDraftKey) | function | ×6 | ×8 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` |
| [`forgetComposerDraft`](#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` |
| [`moveComposerDraft`](#interface-moveComposerDraft) | function | ×2 | ×2 | Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file. | `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` |
| [`tabDraftKey`](#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` |
| [`useComposerDraft`](#interface-useComposerDraft) | function | ×2 | ×2 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/chat/composer/useComposerDraft.ts:81-93` |
| [`appendComposerDraft`](#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` |
| [`composerDraftText`](#interface-composerDraftText) | function | ×1 | ×1 | The message `draftKey`'s composer would send now, without its attachments. | `src/frontend/features/chat/composer/useComposerDraft.ts:71-73` |
| [`newChatDraftKey`](#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |

<a id="interface-piDraftKey"></a>

**`piDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` · function · ×6 files · ×8 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

<a id="interface-forgetComposerDraft"></a>

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

<a id="interface-moveComposerDraft"></a>

**`moveComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` · function · ×2 files · ×2 uses

```ts
export function moveComposerDraft(from: string, to: string): void
```

Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file.

<a id="interface-tabDraftKey"></a>

**`tabDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

<a id="interface-useComposerDraft"></a>

**`useComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:81-93` · function · ×2 files · ×2 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, a Pi session), null keeps the text in memory only
- An empty draft removes its key

<a id="interface-appendComposerDraft"></a>

**`appendComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

<a id="interface-composerDraftText"></a>

**`composerDraftText`** · `src/frontend/features/chat/composer/useComposerDraft.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message `draftKey`'s composer would send now, without its attachments.

<a id="interface-newChatDraftKey"></a>

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.
