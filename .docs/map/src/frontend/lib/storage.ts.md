# `src/frontend/lib/storage.ts`

Safe access to browser storage that never throws, even when storage is blocked, full or missing

It also keeps the unsaved file edits of editors, so that the phone's text editor and the file canvas editor store them the same way.

Provides:
- Reads, writes and removals that fail silently, also during the server render
- A variant that keeps a refused value in memory for this tab, so a draft being edited does not snap back to an older one
- An unsaved edit with the text it began from, kept per editor and file path until the editor forgets it
- Removal of all keys under a prefix except some, to bound caches before they fill the quota

Invariants:
- User and device settings are registered in the settings library, not as keys here
- The editor name is the key prefix of its unsaved edits: renaming one loses the edits already stored

State:
- Values storage refused are held in a module-level map until the tab closes or a later write succeeds

Facts:
- A plain write gives no sign of failure; the in-memory variant detects it by reading the value back
- A value kept in memory must be read with the matching reader, as the plain one returns the older stored value

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/passages/commentStore.ts`](../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/conversation/composer/composerChips.ts`](../features/conversation/composer/composerChips.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](../features/conversation/composer/useDraftAttachments.ts.md)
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
| [`readStorage`](#interface-readStorage) | function | ×13 | ×17 | `localStorage.getItem(key)`, null when storage is unavailable. | `src/frontend/lib/storage.ts:9-15` |
| [`writeStorage`](#interface-writeStorage) | function | ×10 | ×12 | `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. | `src/frontend/lib/storage.ts:18-24` |
| [`removeStorage`](#interface-removeStorage) | function | ×6 | ×7 | `localStorage.removeItem(key)`, silently skipped when storage is unavailable. | `src/frontend/lib/storage.ts:27-33` |
| [`readStorageOrMemory`](#interface-readStorageOrMemory) | function | ×5 | ×5 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:49-51` |
| [`writeStorageOrMemory`](#interface-writeStorageOrMemory) | function | ×5 | ×5 | Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. | `src/frontend/lib/storage.ts:54-61` |
| [`readUnsavedEdit`](#interface-readUnsavedEdit) | function | ×2 | ×4 |  | `src/frontend/lib/storage.ts:69-72` |
| [`storeUnsavedEdit`](#interface-storeUnsavedEdit) | function | ×2 | ×4 | Keep `edit` as the unsaved one of `path`, null forgets it. | `src/frontend/lib/storage.ts:75-77` |
| [`UnsavedEdit`](#interface-UnsavedEdit) | interface | ×1 | ×1 | An unsaved edit of a file and the stored text it began from. | `src/frontend/lib/storage.ts:64` |
| [`removeStorageUnder`](#interface-removeStorageUnder) | function | ×1 | ×1 | Remove every `localStorage` key starting with `prefix` except `keptKeys`. | `src/frontend/lib/storage.ts:36-43` |
| [`UnsavedEditor`](#interface-UnsavedEditor) | type | ×0 | ×0 | The editors that keep unsaved edits, each under its own keys. | `src/frontend/lib/storage.ts:67` |

<a id="interface-readStorage"></a>

**`readStorage`** · `src/frontend/lib/storage.ts:9-15` · function · ×13 files · ×17 uses

```ts
export function readStorage(key: string): string | null
```

`localStorage.getItem(key)`, null when storage is unavailable.

<a id="interface-writeStorage"></a>

**`writeStorage`** · `src/frontend/lib/storage.ts:18-24` · function · ×10 files · ×12 uses

```ts
export function writeStorage(key: string, value: string): void
```

`localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full.

<a id="interface-removeStorage"></a>

**`removeStorage`** · `src/frontend/lib/storage.ts:27-33` · function · ×6 files · ×7 uses

```ts
export function removeStorage(key: string): void
```

`localStorage.removeItem(key)`, silently skipped when storage is unavailable.

<a id="interface-readStorageOrMemory"></a>

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:49-51` · function · ×5 files · ×5 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

<a id="interface-writeStorageOrMemory"></a>

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:54-61` · function · ×5 files · ×5 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it.

<a id="interface-readUnsavedEdit"></a>

**`readUnsavedEdit`** · `src/frontend/lib/storage.ts:69-72` · function · ×2 files · ×4 uses

```ts
export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null
```

<a id="interface-storeUnsavedEdit"></a>

**`storeUnsavedEdit`** · `src/frontend/lib/storage.ts:75-77` · function · ×2 files · ×4 uses

```ts
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void
```

Keep `edit` as the unsaved one of `path`, null forgets it.

<a id="interface-UnsavedEdit"></a>

**`UnsavedEdit`** · `src/frontend/lib/storage.ts:64` · interface · ×1 files · ×1 uses

```ts
export interface UnsavedEdit
```

An unsaved edit of a file and the stored text it began from.

<a id="interface-removeStorageUnder"></a>

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:36-43` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

Remove every `localStorage` key starting with `prefix` except `keptKeys`.

<a id="interface-UnsavedEditor"></a>

**`UnsavedEditor`** · `src/frontend/lib/storage.ts:67` · type · ×0 files · ×0 uses

```ts
export type UnsavedEditor
```

The editors that keep unsaved edits, each under its own keys.
