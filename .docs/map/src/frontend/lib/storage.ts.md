# `src/frontend/lib/storage.ts`

Safe access to browser storage that never throws, even when storage is blocked, full or missing

Provides:
- Reads, writes and removals that fail silently, also during the server render
- A variant that keeps a refused value in memory for this tab, so a draft being edited does not snap back to an older one
- Removal of all keys under a prefix except some, to bound caches before they fill the quota

Invariants:
- User and device settings are registered in the settings library, not as keys here

State:
- Values storage refused are held in a module-level map until the tab closes or a later write succeeds

Facts:
- A plain write gives no sign of failure; the in-memory variant detects it by reading the value back
- A value kept in memory must be read with the matching reader, as the plain one returns the older stored value

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/chat/composer/composerChips.ts`](../features/chat/composer/composerChips.ts.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../features/chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](../features/editor/diff/review.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../features/mobile/drafts.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../features/pi/useSessionWaves.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../hooks/useStoredJson.ts.md)
- [`src/frontend/hooks/useStoredString.ts`](../hooks/useStoredString.ts.md)
- [`src/frontend/lib/clientSetup.ts`](clientSetup.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](settings/userSettings.ts.md)
- [`src/frontend/vitest.setup.ts`](../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readStorage`](#interface-readStorage) | function | ×12 | ×15 | `localStorage.getItem(key)`, null when storage is unavailable. | `src/frontend/lib/storage.ts:8-14` |
| [`writeStorage`](#interface-writeStorage) | function | ×9 | ×11 | `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. | `src/frontend/lib/storage.ts:17-23` |
| [`readStorageOrMemory`](#interface-readStorageOrMemory) | function | ×4 | ×4 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:48-50` |
| [`removeStorage`](#interface-removeStorage) | function | ×4 | ×5 | `localStorage.removeItem(key)`, silently skipped when storage is unavailable. | `src/frontend/lib/storage.ts:26-32` |
| [`writeStorageOrMemory`](#interface-writeStorageOrMemory) | function | ×4 | ×4 | Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. | `src/frontend/lib/storage.ts:53-60` |
| [`removeStorageUnder`](#interface-removeStorageUnder) | function | ×1 | ×1 | Remove every `localStorage` key starting with `prefix` except `keptKeys`. | `src/frontend/lib/storage.ts:35-42` |

<a id="interface-readStorage"></a>

**`readStorage`** · `src/frontend/lib/storage.ts:8-14` · function · ×12 files · ×15 uses

```ts
export function readStorage(key: string): string | null
```

`localStorage.getItem(key)`, null when storage is unavailable.

<a id="interface-writeStorage"></a>

**`writeStorage`** · `src/frontend/lib/storage.ts:17-23` · function · ×9 files · ×11 uses

```ts
export function writeStorage(key: string, value: string): void
```

`localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full.

<a id="interface-readStorageOrMemory"></a>

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:48-50` · function · ×4 files · ×4 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

<a id="interface-removeStorage"></a>

**`removeStorage`** · `src/frontend/lib/storage.ts:26-32` · function · ×4 files · ×5 uses

```ts
export function removeStorage(key: string): void
```

`localStorage.removeItem(key)`, silently skipped when storage is unavailable.

<a id="interface-writeStorageOrMemory"></a>

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:53-60` · function · ×4 files · ×4 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it.

<a id="interface-removeStorageUnder"></a>

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:35-42` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

Remove every `localStorage` key starting with `prefix` except `keptKeys`.
