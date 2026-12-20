# `src/frontend/lib/storage.ts`

Best-effort `localStorage` access: reads, writes and removals never throw (server render, blocked or full storage).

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
- [`src/frontend/features/threads/threadSessions.ts`](../features/threads/threadSessions.ts.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)
- [`src/frontend/hooks/useStoredJson.ts`](../hooks/useStoredJson.ts.md)
- [`src/frontend/hooks/useStoredString.ts`](../hooks/useStoredString.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readStorage`](#interface-readStorage) | function | ×11 | ×14 | `localStorage.getItem(key)`, null when storage is unavailable. | `src/frontend/lib/storage.ts:7-13` |
| [`writeStorage`](#interface-writeStorage) | function | ×10 | ×14 | `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. | `src/frontend/lib/storage.ts:16-22` |
| [`removeStorage`](#interface-removeStorage) | function | ×3 | ×3 | `localStorage.removeItem(key)`, silently skipped when storage is unavailable. | `src/frontend/lib/storage.ts:25-31` |
| [`readStorageOrMemory`](#interface-readStorageOrMemory) | function | ×2 | ×2 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:47-49` |
| [`writeStorageOrMemory`](#interface-writeStorageOrMemory) | function | ×2 | ×2 | Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. | `src/frontend/lib/storage.ts:52-59` |
| [`removeStorageUnder`](#interface-removeStorageUnder) | function | ×1 | ×1 | Remove every `localStorage` key starting with `prefix` except `keptKeys`. | `src/frontend/lib/storage.ts:34-41` |

<a id="interface-readStorage"></a>

**`readStorage`** · `src/frontend/lib/storage.ts:7-13` · function · ×11 files · ×14 uses

```ts
export function readStorage(key: string): string | null
```

`localStorage.getItem(key)`, null when storage is unavailable.

<a id="interface-writeStorage"></a>

**`writeStorage`** · `src/frontend/lib/storage.ts:16-22` · function · ×10 files · ×14 uses

```ts
export function writeStorage(key: string, value: string): void
```

`localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full.

<a id="interface-removeStorage"></a>

**`removeStorage`** · `src/frontend/lib/storage.ts:25-31` · function · ×3 files · ×3 uses

```ts
export function removeStorage(key: string): void
```

`localStorage.removeItem(key)`, silently skipped when storage is unavailable.

<a id="interface-readStorageOrMemory"></a>

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:47-49` · function · ×2 files · ×2 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

<a id="interface-writeStorageOrMemory"></a>

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:52-59` · function · ×2 files · ×2 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it.

<a id="interface-removeStorageUnder"></a>

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:34-41` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

Remove every `localStorage` key starting with `prefix` except `keptKeys`.
