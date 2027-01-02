# `src/frontend/components/ui/ListRow.tsx`

One-line entry of a sidebar list with state dot, title, details and hover actions.

Provides:
- A row with optional second line, whose action buttons take the details' place on hover or keyboard focus
- The title colour for shown and other entries

Facts:
- Actions are hidden by width, so they stay reachable by keyboard
- On a device without hover the actions always show, beside the details
- A null mark keeps the dot's column free; leaving it out removes the column

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/Library.tsx`](Library.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](../../features/factory/panel/FactoryTree.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](../../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ListRow`](#interface-ListRow) | function | ×5 | ×6 |  | `src/frontend/components/ui/ListRow.tsx:46-72` |
| [`ListRowProps`](#interface-ListRowProps) | interface | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:18-41` |
| [`RowAction`](#interface-RowAction) | interface | ×1 | ×2 |  | `src/frontend/components/ui/ListRow.tsx:10-16` |
| [`entryTitleClass`](#interface-entryTitleClass) | constant | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:8` |

<a id="interface-ListRow"></a>

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:46-72` · function · ×5 files · ×6 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, isShown = false, isMuted = false, wraps = false, isUnread = false, onOpen, className }: ListRowProps)
```

<a id="interface-ListRowProps"></a>

**`ListRowProps`** · `src/frontend/components/ui/ListRow.tsx:18-41` · interface · ×1 files · ×1 uses

```tsx
export interface ListRowProps
```

<a id="interface-RowAction"></a>

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:10-16` · interface · ×1 files · ×2 uses

```tsx
export interface RowAction
```

<a id="interface-entryTitleClass"></a>

**`entryTitleClass`** · `src/frontend/components/ui/ListRow.tsx:8` · constant · ×1 files · ×1 uses

```tsx
export const entryTitleClass
```
