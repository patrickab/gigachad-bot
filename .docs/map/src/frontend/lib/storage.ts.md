# `src/frontend/lib/storage.ts`

Best-effort `localStorage` access: reads, writes and removals never throw (server render, blocked or full storage);…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/contexts/SettingsContext.tsx`](../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/composer/composerChips.ts`](../features/chat/composer/composerChips.ts.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../features/chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](../features/editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](../features/editor/diff/useDiffLayout.ts.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../features/pi/useSessionWaves.ts.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)
- [`src/frontend/hooks/useGlassMode.ts`](../hooks/useGlassMode.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../hooks/useStoredJson.ts.md)
- [`src/frontend/hooks/useStoredString.ts`](../hooks/useStoredString.ts.md)
- [`src/frontend/lib/clientSetup.ts`](clientSetup.ts.md)
- [`src/frontend/vitest.setup.ts`](../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readStorage`](#interface-readStorage) | function | ×11 | ×14 | `localStorage.getItem(key)`, null when storage is unavailable. | `src/frontend/lib/storage.ts:12-18` |
| [`writeStorage`](#interface-writeStorage) | function | ×10 | ×14 | `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. | `src/frontend/lib/storage.ts:21-27` |
| [`removeStorage`](#interface-removeStorage) | function | ×4 | ×4 | `localStorage.removeItem(key)`, silently skipped when storage is unavailable. | `src/frontend/lib/storage.ts:30-36` |
| [`readStorageOrMemory`](#interface-readStorageOrMemory) | function | ×2 | ×2 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:52-54` |
| [`writeStorageOrMemory`](#interface-writeStorageOrMemory) | function | ×2 | ×2 | Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. | `src/frontend/lib/storage.ts:57-64` |
| [`STORAGE_KEY_GLASS`](#interface-STORAGE_KEY_GLASS) | constant | ×1 | ×1 |  | `src/frontend/lib/storage.ts:8` |
| [`STORAGE_KEY_NEOVIM`](#interface-STORAGE_KEY_NEOVIM) | constant | ×1 | ×2 |  | `src/frontend/lib/storage.ts:9` |
| [`STORAGE_KEY_THEME`](#interface-STORAGE_KEY_THEME) | constant | ×1 | ×1 | App-wide setting keys; `app/layout.tsx` reads the theme key in its inline script too. | `src/frontend/lib/storage.ts:7` |
| [`removeStorageUnder`](#interface-removeStorageUnder) | function | ×1 | ×1 | Remove every `localStorage` key starting with `prefix` except `keptKeys`. | `src/frontend/lib/storage.ts:39-46` |

<a id="interface-readStorage"></a>

**`readStorage`** · `src/frontend/lib/storage.ts:12-18` · function · ×11 files · ×14 uses

```ts
export function readStorage(key: string): string | null
```

`localStorage.getItem(key)`, null when storage is unavailable.

<a id="interface-writeStorage"></a>

**`writeStorage`** · `src/frontend/lib/storage.ts:21-27` · function · ×10 files · ×14 uses

```ts
export function writeStorage(key: string, value: string): void
```

`localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full.

<a id="interface-removeStorage"></a>

**`removeStorage`** · `src/frontend/lib/storage.ts:30-36` · function · ×4 files · ×4 uses

```ts
export function removeStorage(key: string): void
```

`localStorage.removeItem(key)`, silently skipped when storage is unavailable.

<a id="interface-readStorageOrMemory"></a>

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:52-54` · function · ×2 files · ×2 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

<a id="interface-writeStorageOrMemory"></a>

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:57-64` · function · ×2 files · ×2 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it.

<a id="interface-STORAGE_KEY_GLASS"></a>

**`STORAGE_KEY_GLASS`** · `src/frontend/lib/storage.ts:8` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_GLASS
```

<a id="interface-STORAGE_KEY_NEOVIM"></a>

**`STORAGE_KEY_NEOVIM`** · `src/frontend/lib/storage.ts:9` · constant · ×1 files · ×2 uses

```ts
export const STORAGE_KEY_NEOVIM
```

<a id="interface-STORAGE_KEY_THEME"></a>

**`STORAGE_KEY_THEME`** · `src/frontend/lib/storage.ts:7` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_THEME
```

App-wide setting keys; `app/layout.tsx` reads the theme key in its inline script too.

<a id="interface-removeStorageUnder"></a>

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:39-46` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

Remove every `localStorage` key starting with `prefix` except `keptKeys`.
