# `src/frontend/hooks/useStoredString.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/storage.ts`](../lib/storage.ts.md)

## Imported by

- [`src/frontend/components/ui/columnResize.tsx`](../components/ui/columnResize.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/hooks/useStoredJson.ts`](useStoredJson.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useStoredString`](#interface-useStoredString) | function | ×5 | ×6 | The `localStorage` string under `key` (null when missing or `key` is null), kept in sync across components and tabs.… | `src/frontend/hooks/useStoredString.ts:26-32` |

<a id="interface-useStoredString"></a>

**`useStoredString`** · `src/frontend/hooks/useStoredString.ts:26-32` · function · ×5 files · ×6 uses

```ts
export function useStoredString(key: string | null): [string | null, (next: string | null) => void]
```

The `localStorage` string under `key` (null when missing or `key` is null), kept in sync across components and tabs. Setting null removes it.
