# `src/frontend/features/conversation/composer/useComposerDraft.ts`

The composer's unsent text per conversation, persisted in `localStorage` best effort. Used by `ChatInput`.

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/content/passages/commentStore.ts`](../../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](../../../components/content/passages/passage.ts.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](useDraftAttachments.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../chat/useChatPersistence.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useComposerDraft`](#interface-useComposerDraft) | function | ×3 | ×3 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/conversation/composer/useComposerDraft.ts:85-97` |
| [`forgetComposerDraft`](#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` |
| [`moveComposerDraft`](#interface-moveComposerDraft) | function | ×2 | ×3 | Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its… | `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` |
| [`tabDraftKey`](#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` |
| [`appendComposerDraft`](#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` |
| [`composerDraftText`](#interface-composerDraftText) | function | ×1 | ×1 | The message `draftKey`'s composer would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:74-77` |
| [`newChatDraftKey`](#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` |

<a id="interface-useComposerDraft"></a>

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:85-97` · function · ×3 files · ×3 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, an agent session), null keeps the text in memory only
- An empty draft removes its key

<a id="interface-forgetComposerDraft"></a>

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed.

<a id="interface-moveComposerDraft"></a>

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its file. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

<a id="interface-tabDraftKey"></a>

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

<a id="interface-appendComposerDraft"></a>

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

<a id="interface-composerDraftText"></a>

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:74-77` · function · ×1 files · ×1 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message `draftKey`'s composer would send now, without its attachments.

<a id="interface-newChatDraftKey"></a>

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.
