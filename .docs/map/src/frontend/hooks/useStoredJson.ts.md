# `src/frontend/hooks/useStoredJson.ts`

React hook for a validated JSON value kept in browser storage and synced across components and tabs

Consumes:
- A stable parse function that turns any decoded JSON, or undefined, into a valid value

Provides:
- Missing or malformed storage never throws: the parse function gets undefined and supplies the default
- Updates start from what storage holds now, so a write from another tab is not lost

Facts:
- The value must survive JSON serialization, so sets, maps and dates need converting
- When storage refuses a write the update is lost silently

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](useStoredString.ts.md)
- [`src/frontend/lib/storage.ts`](../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/navigation/useArchivedDirectories.ts`](../features/navigation/useArchivedDirectories.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../features/pi/SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useStoredJson`](#interface-useStoredJson) | function | ×5 | ×6 | JSON value under `key` in `localStorage`, kept in sync across components and tabs. | `src/frontend/hooks/useStoredJson.ts:24-31` |

<a id="interface-useStoredJson"></a>

**`useStoredJson`** · `src/frontend/hooks/useStoredJson.ts:24-31` · function · ×5 files · ×6 uses

```ts
export function useStoredJson<T>(key: string, parse: (raw: unknown) => T): [T, (update: (latest: T) => T) => void]
```

JSON value under `key` in `localStorage`, kept in sync across components and tabs.

- `parse` turns the decoded JSON (undefined when missing or malformed) into a `T`, which must survive `JSON.stringify`; it must be stable
- `update` applies to the stored value, so a write from another tab is not lost
