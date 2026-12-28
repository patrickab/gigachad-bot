# `src/frontend/lib/storage.ts`

Safe access to browser storage that never throws, even when storage is blocked, full or missing

It also keeps the unsaved file edits of editors, so that the phone's text editor and the file canvas editor store them the same way.

Provides:
- Reads, writes and removals that never throw, also during the server render; a write answers whether the value was stored
- A variant that keeps a refused value in memory for this tab, so a draft being edited does not snap back to an older one
- An unsaved edit with the text it began from, kept per editor and file path until the editor forgets it
- Removal of all keys under a prefix except some, to bound caches before they fill the quota

Invariants:
- User and device settings are registered in the settings library, not as keys here
- The editor name is the key prefix of its unsaved edits: renaming one loses the edits already stored

State:
- Values storage refused are held in a module-level map until the tab closes or a later write or removal succeeds

Facts:
- A value kept in memory must be read with the matching reader, as the plain one returns the older stored value

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/passages/commentStore.ts`](../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/conversation/composer/draftStore.ts`](../features/conversation/composer/draftStore.ts.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/oldScratch.ts`](../features/editor/canvas/oldScratch.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](../features/editor/diff/review.ts.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/setup/useSetupQuestion.ts`](../features/factory/panel/setup/useSetupQuestion.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../features/mobile/drafts.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/hooks/useStoredJson.ts`](../hooks/useStoredJson.ts.md)
- [`src/frontend/hooks/useStoredString.ts`](../hooks/useStoredString.ts.md)
- [`src/frontend/lib/clientSetup.ts`](clientSetup.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](settings/userSettings.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](theme/customTheme.ts.md)
- [`src/frontend/vitest.setup.ts`](../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readStorage`](#interface-readStorage) | function | ×13 | ×16 |  | `src/frontend/lib/storage.ts:4-10` |
| [`writeStorage`](#interface-writeStorage) | function | ×10 | ×11 | Store `value`; false when storage is unavailable or full. | `src/frontend/lib/storage.ts:13-20` |
| [`removeStorage`](#interface-removeStorage) | function | ×5 | ×6 |  | `src/frontend/lib/storage.ts:22-28` |
| [`readStorageOrMemory`](#interface-readStorageOrMemory) | function | ×3 | ×4 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:42-44` |
| [`writeStorageOrMemory`](#interface-writeStorageOrMemory) | function | ×3 | ×4 | Store `value` (null removes it); one the browser refuses stays in memory for this tab. | `src/frontend/lib/storage.ts:47-53` |
| [`readUnsavedEdit`](#interface-readUnsavedEdit) | function | ×2 | ×4 |  | `src/frontend/lib/storage.ts:60-63` |
| [`storeUnsavedEdit`](#interface-storeUnsavedEdit) | function | ×2 | ×4 | Keep `edit` as the unsaved one of `path`; null forgets it. | `src/frontend/lib/storage.ts:66-68` |
| [`UnsavedEdit`](#interface-UnsavedEdit) | interface | ×1 | ×1 | An unsaved edit of a file and the stored text it began from. | `src/frontend/lib/storage.ts:56` |
| [`removeStorageUnder`](#interface-removeStorageUnder) | function | ×1 | ×1 |  | `src/frontend/lib/storage.ts:30-37` |
| [`UnsavedEditor`](#interface-UnsavedEditor) | type | ×0 | ×0 |  | `src/frontend/lib/storage.ts:58` |

<a id="interface-readStorage"></a>

**`readStorage`** · `src/frontend/lib/storage.ts:4-10` · function · ×13 files · ×16 uses

```ts
export function readStorage(key: string): string | null
```

<a id="interface-writeStorage"></a>

**`writeStorage`** · `src/frontend/lib/storage.ts:13-20` · function · ×10 files · ×11 uses

```ts
export function writeStorage(key: string, value: string): boolean
```

Store `value`; false when storage is unavailable or full.

<a id="interface-removeStorage"></a>

**`removeStorage`** · `src/frontend/lib/storage.ts:22-28` · function · ×5 files · ×6 uses

```ts
export function removeStorage(key: string): void
```

<a id="interface-readStorageOrMemory"></a>

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:42-44` · function · ×3 files · ×4 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

<a id="interface-writeStorageOrMemory"></a>

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:47-53` · function · ×3 files · ×4 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` (null removes it); one the browser refuses stays in memory for this tab.

<a id="interface-readUnsavedEdit"></a>

**`readUnsavedEdit`** · `src/frontend/lib/storage.ts:60-63` · function · ×2 files · ×4 uses

```ts
export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null
```

<a id="interface-storeUnsavedEdit"></a>

**`storeUnsavedEdit`** · `src/frontend/lib/storage.ts:66-68` · function · ×2 files · ×4 uses

```ts
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void
```

Keep `edit` as the unsaved one of `path`; null forgets it.

<a id="interface-UnsavedEdit"></a>

**`UnsavedEdit`** · `src/frontend/lib/storage.ts:56` · interface · ×1 files · ×1 uses

```ts
export interface UnsavedEdit
```

An unsaved edit of a file and the stored text it began from.

<a id="interface-removeStorageUnder"></a>

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

<a id="interface-UnsavedEditor"></a>

**`UnsavedEditor`** · `src/frontend/lib/storage.ts:58` · type · ×0 files · ×0 uses

```ts
export type UnsavedEditor
```
