# `src/frontend/lib/storage.ts`

Safe access to browser storage, and the choice of where a window's state such as its open tabs is kept.

Storage can be blocked, full or missing, and none of these may throw into a screen. It also keeps the unsaved file edits of editors, so that the phone's text editor and the file canvas editor store them the same way.

Consumes:
- The platform layer: whether the app runs in the desktop app, and against which server
- The preview id of a factory preview (`NEXT_PUBLIC_PREVIEW_ID` in `factory.yaml`)

Provides:
- Reads, writes and removals that never throw, also during the server render; a write answers whether the value was stored
- State of the open window: per browser tab in a browser, outlasting a restart in the desktop app, kept apart per preview and per server
- A variant that keeps a refused value in memory for this tab, so a draft being edited does not snap back to an older one
- The list of keys under a prefix, those held only in memory included
- An unsaved edit with the text it began from, kept per editor and file path until the editor forgets it
- Removal of all keys under a prefix except some, to bound caches before they fill the quota

Invariants:
- User and device settings are registered in the settings library, not as keys here
- The editor name is the key prefix of its unsaved edits: renaming one loses the edits already stored

State:
- Values storage refused are held in a module-level map until the tab closes or a later write or removal succeeds
- Window state lies in `sessionStorage` in a browser and in `localStorage` in the desktop app

Facts:
- The window state key carries the preview id and server origin, since previews share an origin but not their database and the bundled desktop app has one origin for every server
- A preview's id is its data folder, so it stays the same on a fresh database copy: tabs of chats made in the dropped copy are still restored
- Window state that storage refuses is not kept in memory, so it lasts only until the reload
- A value kept in memory must be read with the matching reader, as the plain one returns the older stored value

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/platform/index.ts`](platform/index.ts.md)

## Imported by

- [`src/frontend/components/content/passages/commentStore.ts`](../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/oldScratch.ts`](../features/editor/canvas/oldScratch.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](../features/editor/diff/review.ts.md)
- [`src/frontend/features/factory/panel/setup/useSetupQuestion.ts`](../features/factory/panel/setup/useSetupQuestion.ts.md)
- [`src/frontend/features/factory/panel/useLastLook.ts`](../features/factory/panel/useLastLook.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../features/mobile/drafts.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../hooks/useStoredJson.ts.md)
- [`src/frontend/hooks/useStoredString.ts`](../hooks/useStoredString.ts.md)
- [`src/frontend/lib/draftStore.ts`](draftStore.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](settings/userSettings.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](theme/customTheme.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readStorage`](#interface-readStorage) | function | ×12 | ×15 |  | `src/frontend/lib/storage.ts:6-12` |
| [`writeStorage`](#interface-writeStorage) | function | ×9 | ×10 | Store `value`; false when storage is unavailable or full. | `src/frontend/lib/storage.ts:15-22` |
| [`removeStorage`](#interface-removeStorage) | function | ×4 | ×5 |  | `src/frontend/lib/storage.ts:24-30` |
| [`readSessionState`](#interface-readSessionState) | function | ×3 | ×3 | What this window last stored under `name` with `writeSessionState`, also after a reload and, in the desktop app, a… | `src/frontend/lib/storage.ts:51-57` |
| [`readStorageOrMemory`](#interface-readStorageOrMemory) | function | ×3 | ×4 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:71-73` |
| [`writeSessionState`](#interface-writeSessionState) | function | ×3 | ×3 | Keep `value` for `readSessionState`; with storage unavailable or full it is not kept. | `src/frontend/lib/storage.ts:60-66` |
| [`writeStorageOrMemory`](#interface-writeStorageOrMemory) | function | ×3 | ×4 | Store `value` (null removes it); one the browser refuses stays in memory for this tab. | `src/frontend/lib/storage.ts:87-93` |
| [`readUnsavedEdit`](#interface-readUnsavedEdit) | function | ×2 | ×5 |  | `src/frontend/lib/storage.ts:100-103` |
| [`storeUnsavedEdit`](#interface-storeUnsavedEdit) | function | ×2 | ×6 | Keep `edit` as the unsaved one of `path`; null forgets it. | `src/frontend/lib/storage.ts:106-108` |
| [`UnsavedEdit`](#interface-UnsavedEdit) | interface | ×1 | ×1 | An unsaved edit of a file and the stored text it began from. | `src/frontend/lib/storage.ts:96` |
| [`removeStorageUnder`](#interface-removeStorageUnder) | function | ×1 | ×1 |  | `src/frontend/lib/storage.ts:32-39` |
| [`storageKeysUnder`](#interface-storageKeysUnder) | function | ×1 | ×1 | The keys under `prefix` that `readStorageOrMemory` has a value for. | `src/frontend/lib/storage.ts:76-84` |
| [`UnsavedEditor`](#interface-UnsavedEditor) | type | ×0 | ×0 |  | `src/frontend/lib/storage.ts:98` |

<a id="interface-readStorage"></a>

**`readStorage`** · `src/frontend/lib/storage.ts:6-12` · function · ×12 files · ×15 uses

```ts
export function readStorage(key: string): string | null
```

<a id="interface-writeStorage"></a>

**`writeStorage`** · `src/frontend/lib/storage.ts:15-22` · function · ×9 files · ×10 uses

```ts
export function writeStorage(key: string, value: string): boolean
```

Store `value`; false when storage is unavailable or full.

<a id="interface-removeStorage"></a>

**`removeStorage`** · `src/frontend/lib/storage.ts:24-30` · function · ×4 files · ×5 uses

```ts
export function removeStorage(key: string): void
```

<a id="interface-readSessionState"></a>

**`readSessionState`** · `src/frontend/lib/storage.ts:51-57` · function · ×3 files · ×3 uses

```ts
export function readSessionState(name: string): string | null
```

What this window last stored under `name` with `writeSessionState`, also after a reload and, in the desktop app, a restart.

<a id="interface-readStorageOrMemory"></a>

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:71-73` · function · ×3 files · ×4 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

<a id="interface-writeSessionState"></a>

**`writeSessionState`** · `src/frontend/lib/storage.ts:60-66` · function · ×3 files · ×3 uses

```ts
export function writeSessionState(name: string, value: string): void
```

Keep `value` for `readSessionState`; with storage unavailable or full it is not kept.

<a id="interface-writeStorageOrMemory"></a>

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:87-93` · function · ×3 files · ×4 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` (null removes it); one the browser refuses stays in memory for this tab.

<a id="interface-readUnsavedEdit"></a>

**`readUnsavedEdit`** · `src/frontend/lib/storage.ts:100-103` · function · ×2 files · ×5 uses

```ts
export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null
```

<a id="interface-storeUnsavedEdit"></a>

**`storeUnsavedEdit`** · `src/frontend/lib/storage.ts:106-108` · function · ×2 files · ×6 uses

```ts
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void
```

Keep `edit` as the unsaved one of `path`; null forgets it.

<a id="interface-UnsavedEdit"></a>

**`UnsavedEdit`** · `src/frontend/lib/storage.ts:96` · interface · ×1 files · ×1 uses

```ts
export interface UnsavedEdit
```

An unsaved edit of a file and the stored text it began from.

<a id="interface-removeStorageUnder"></a>

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:32-39` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

<a id="interface-storageKeysUnder"></a>

**`storageKeysUnder`** · `src/frontend/lib/storage.ts:76-84` · function · ×1 files · ×1 uses

```ts
export function storageKeysUnder(prefix: string): string[]
```

The keys under `prefix` that `readStorageOrMemory` has a value for.

<a id="interface-UnsavedEditor"></a>

**`UnsavedEditor`** · `src/frontend/lib/storage.ts:98` · type · ×0 files · ×0 uses

```ts
export type UnsavedEditor
```
