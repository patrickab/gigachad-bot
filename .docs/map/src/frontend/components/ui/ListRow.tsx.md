# `src/frontend/components/ui/ListRow.tsx`

One-line entry of a sidebar list with state dot, title, details and hover actions, also as a card head.

Provides:
- The row, the status card and its head, and the title colour for shown entries

Facts:
- Actions are hidden by width, so they stay reachable by keyboard
- A null mark keeps the dot's column free; leaving it out removes the column

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/Library.tsx`](Library.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](../../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ListRow`](#interface-ListRow) | function | ×3 | ×4 |  | `src/frontend/components/ui/ListRow.tsx:44-70` |
| [`RowAction`](#interface-RowAction) | interface | ×2 | ×3 |  | `src/frontend/components/ui/ListRow.tsx:11-17` |
| [`StatusCardHead`](#interface-StatusCardHead) | function | ×2 | ×2 | The line at the top of a `StatusCard`. | `src/frontend/components/ui/ListRow.tsx:78-80` |
| [`ListRowProps`](#interface-ListRowProps) | interface | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:19-38` |
| [`StatusCard`](#interface-StatusCard) | function | ×1 | ×4 | The card around a `StatusCardHead` and what belongs below it. | `src/frontend/components/ui/ListRow.tsx:73-75` |
| [`entryTitleClass`](#interface-entryTitleClass) | constant | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:9` |

<a id="interface-ListRow"></a>

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:44-70` · function · ×3 files · ×4 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, isShown = false, isMuted = false, onOpen, className }: ListRowProps)
```

<a id="interface-RowAction"></a>

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:11-17` · interface · ×2 files · ×3 uses

```tsx
export interface RowAction
```

<a id="interface-StatusCardHead"></a>

**`StatusCardHead`** · `src/frontend/components/ui/ListRow.tsx:78-80` · function · ×2 files · ×2 uses

```tsx
export function StatusCardHead(row: Omit<ListRowProps, "className">)
```

The line at the top of a `StatusCard`.

<a id="interface-ListRowProps"></a>

**`ListRowProps`** · `src/frontend/components/ui/ListRow.tsx:19-38` · interface · ×1 files · ×1 uses

```tsx
export interface ListRowProps
```

<a id="interface-StatusCard"></a>

**`StatusCard`** · `src/frontend/components/ui/ListRow.tsx:73-75` · function · ×1 files · ×4 uses

```tsx
export function StatusCard({ name, className, children }: { name: string; className?: string; children: ReactNode })
```

The card around a `StatusCardHead` and what belongs below it.

<a id="interface-entryTitleClass"></a>

**`entryTitleClass`** · `src/frontend/components/ui/ListRow.tsx:9` · constant · ×1 files · ×1 uses

```tsx
export const entryTitleClass
```
