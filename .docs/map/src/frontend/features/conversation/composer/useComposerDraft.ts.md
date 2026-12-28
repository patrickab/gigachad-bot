# `src/frontend/features/conversation/composer/useComposerDraft.ts`

What a conversation's composer holds unsent, by draft key: its text, and what moves or goes together with it (chips,…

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
- [`src/frontend/features/pi/HostPicker.tsx`](../../pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`composerDraftText`](#interface-composerDraftText) | function | ×2 | ×2 | The message the composer of `draftKey` would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:53-56` |
| [`forgetComposerDraft`](#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the text, chips, attachments and comments of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` |
| [`moveComposerDraft`](#interface-moveComposerDraft) | function | ×2 | ×3 | Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are… | `src/frontend/features/conversation/composer/useComposerDraft.ts:43-50` |
| [`tabDraftKey`](#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` |
| [`useComposerDraft`](#interface-useComposerDraft) | function | ×2 | ×2 | The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts. | `src/frontend/features/conversation/composer/useComposerDraft.ts:59-65` |
| [`appendComposerDraft`](#interface-appendComposerDraft) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` |
| [`newChatDraftKey`](#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab. | `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` |

<a id="interface-composerDraftText"></a>

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:53-56` · function · ×2 files · ×2 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message the composer of `draftKey` would send now, without its attachments.

<a id="interface-forgetComposerDraft"></a>

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the text, chips, attachments and comments of `draftKey`.

<a id="interface-moveComposerDraft"></a>

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:43-50` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

<a id="interface-tabDraftKey"></a>

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

<a id="interface-useComposerDraft"></a>

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:59-65` · function · ×2 files · ×2 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts.

<a id="interface-appendComposerDraft"></a>

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

<a id="interface-newChatDraftKey"></a>

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab.
