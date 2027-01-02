# `src/frontend/lib/draftStore.ts`

Stores for what the user typed or attached but did not send yet, one value per draft key, kept in `localStorage` and…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/storage.ts`](storage.ts.md)

## Imported by

- [`src/frontend/components/content/passages/commentStore.ts`](../components/content/passages/commentStore.ts.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](../features/conversation/composer/composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](../features/conversation/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../features/factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/mobile/drafts.ts`](../features/mobile/drafts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDraftValue`](#interface-useDraftValue) | function | ×6 | ×7 | The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the component unmounts. | `src/frontend/lib/draftStore.ts:120-131` |
| [`createDraftStore`](#interface-createDraftStore) | function | ×3 | ×3 | A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory. | `src/frontend/lib/draftStore.ts:32-96` |
| [`dropSentDraft`](#interface-dropSentDraft) | function | ×3 | ×4 | Empty the draft of `key` once `sent` went out, unless it was changed meanwhile. | `src/frontend/lib/draftStore.ts:115-117` |
| [`textDrafts`](#interface-textDrafts) | constant | ×3 | ×25 | The unsent texts of the desktop, by draft key. | `src/frontend/lib/draftStore.ts:109` |
| [`PHONE_DRAFT_PREFIX`](#interface-PHONE_DRAFT_PREFIX) | constant | ×2 | ×3 | The phone's composers keep their unsent texts under this prefix. | `src/frontend/lib/draftStore.ts:112` |
| [`createTextDraftStore`](#interface-createTextDraftStore) | function | ×1 | ×1 |  | `src/frontend/lib/draftStore.ts:98-106` |
| [`DraftStore`](#interface-DraftStore) | interface | ×0 | ×0 |  | `src/frontend/lib/draftStore.ts:21-29` |

<a id="interface-useDraftValue"></a>

**`useDraftValue`** · `src/frontend/lib/draftStore.ts:120-131` · function · ×6 files · ×7 uses

```ts
export function useDraftValue<Value>(store: DraftStore<Value>, draftKey: string | null): { key: string; value: Value }
```

The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the component unmounts.

<a id="interface-createDraftStore"></a>

**`createDraftStore`** · `src/frontend/lib/draftStore.ts:32-96` · function · ×3 files · ×3 uses

```ts
export function createDraftStore<Value>({ storagePrefix, empty, isEmpty, parse, serialize }: DraftFormat<Value>): DraftStore<Value>
```

A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory.

<a id="interface-dropSentDraft"></a>

**`dropSentDraft`** · `src/frontend/lib/draftStore.ts:115-117` · function · ×3 files · ×4 uses

```ts
export function dropSentDraft(store: DraftStore<string>, key: string, sent: string): void
```

Empty the draft of `key` once `sent` went out, unless it was changed meanwhile.

<a id="interface-textDrafts"></a>

**`textDrafts`** · `src/frontend/lib/draftStore.ts:109` · constant · ×3 files · ×25 uses

```ts
export const textDrafts
```

The unsent texts of the desktop, by draft key.

<a id="interface-PHONE_DRAFT_PREFIX"></a>

**`PHONE_DRAFT_PREFIX`** · `src/frontend/lib/draftStore.ts:112` · constant · ×2 files · ×3 uses

```ts
export const PHONE_DRAFT_PREFIX
```

The phone's composers keep their unsent texts under this prefix.

<a id="interface-createTextDraftStore"></a>

**`createTextDraftStore`** · `src/frontend/lib/draftStore.ts:98-106` · function · ×1 files · ×1 uses

```ts
export function createTextDraftStore(storagePrefix: string): DraftStore<string>
```

<a id="interface-DraftStore"></a>

**`DraftStore`** · `src/frontend/lib/draftStore.ts:21-29` · interface · ×0 files · ×0 uses

```ts
export interface DraftStore<Value>
```
