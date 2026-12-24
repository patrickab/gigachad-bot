# `src/frontend/hooks/useStoredString.ts`

React hook for a string kept in browser storage and synced across components and tabs

Consumes:
- Best-effort browser storage that never throws

Provides:
- Every reader refreshes after a write through this hook in the same tab, and after any write from another tab

Facts:
- The browser's storage event reaches other tabs only, so writes also fire an own window event for this tab
- A direct storage write elsewhere in the same tab does not refresh readers
- The server render and hydration see null
- A null key reads null and ignores writes

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/storage.ts`](../lib/storage.ts.md)

## Imported by

- [`src/frontend/components/ui/columnResize.tsx`](../components/ui/columnResize.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](useStoredJson.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../lib/settings/deviceSettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useStoredString`](#interface-useStoredString) | function | ×4 | ×6 | The `localStorage` string under `key` (null when missing or `key` is null), kept in sync across components and tabs.… | `src/frontend/hooks/useStoredString.ts:26-32` |

<a id="interface-useStoredString"></a>

**`useStoredString`** · `src/frontend/hooks/useStoredString.ts:26-32` · function · ×4 files · ×6 uses

```ts
export function useStoredString(key: string | null): [string | null, (next: string | null) => void]
```

The `localStorage` string under `key` (null when missing or `key` is null), kept in sync across components and tabs. Setting null removes it.
