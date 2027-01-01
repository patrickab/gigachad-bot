# `src/frontend/features/conversation/composer/draftStore.ts`

Builds the stores that keep the message box's unsent content per conversation across reloads and browser tabs.

Consumes:
- Browser storage that falls back to memory when `localStorage` refuses a value
- The data layer's frame scheduler, which falls back to a short timer when no frame comes

Provides:
- Writing an empty value removes the stored one
- Subscribers hear writes of this tab and storage events of other tabs
- A typed write is readable at once, while subscribers hear of it with the next frame, once for all writes until then
- A null draft key keeps the value in memory until the message box unmounts

Invariants:
- `read` returns the same object for the same stored text, as `useSyncExternalStore` needs
- A format's `parse` answers its empty value for text it cannot read

State:
- Per store: in-memory values, the last parsed value per key, the listeners and one pending frame notice, cancelled when the last listener leaves

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/composerChips.ts`](composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](useComposerDraft.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](useDraftAttachments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createDraftStore`](#interface-createDraftStore) | function | ×3 | ×3 | A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory. | `src/frontend/features/conversation/composer/draftStore.ts:32-96` |
| [`useDraftValue`](#interface-useDraftValue) | function | ×3 | ×3 | The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the composer unmounts. | `src/frontend/features/conversation/composer/draftStore.ts:99-110` |
| [`DraftStore`](#interface-DraftStore) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/composer/draftStore.ts:21-29` |

<a id="interface-createDraftStore"></a>

**`createDraftStore`** · `src/frontend/features/conversation/composer/draftStore.ts:32-96` · function · ×3 files · ×3 uses

```ts
export function createDraftStore<Value>({ storagePrefix, empty, isEmpty, parse, serialize }: DraftFormat<Value>): DraftStore<Value>
```

A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory.

<a id="interface-useDraftValue"></a>

**`useDraftValue`** · `src/frontend/features/conversation/composer/draftStore.ts:99-110` · function · ×3 files · ×3 uses

```ts
export function useDraftValue<Value>(store: DraftStore<Value>, draftKey: string | null): { key: string; value: Value }
```

The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the composer unmounts.

<a id="interface-DraftStore"></a>

**`DraftStore`** · `src/frontend/features/conversation/composer/draftStore.ts:21-29` · interface · ×0 files · ×0 uses

```ts
export interface DraftStore<Value>
```
