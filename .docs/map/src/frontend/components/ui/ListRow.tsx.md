# `src/frontend/components/ui/ListRow.tsx`

One entry of a list in a sidebar on a single line, with an optional second one, and the card that carries such a line…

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
| [`ListRow`](#interface-ListRow) | function | ×3 | ×4 |  | `src/frontend/components/ui/ListRow.tsx:51-77` |
| [`RowAction`](#interface-RowAction) | interface | ×2 | ×2 |  | `src/frontend/components/ui/ListRow.tsx:15-21` |
| [`StatusCard`](#interface-StatusCard) | function | ×1 | ×4 | The card around a `StatusCardHead` and what belongs below it; `name` is its accessible name. | `src/frontend/components/ui/ListRow.tsx:80-82` |
| [`StatusCardHead`](#interface-StatusCardHead) | function | ×1 | ×2 | The line at the top of a `StatusCard`. A child of its own, since a tree draws it as its root row. | `src/frontend/components/ui/ListRow.tsx:85-87` |
| [`entryTitleClass`](#interface-entryTitleClass) | constant | ×1 | ×1 | The title of an entry in a sidebar: bright for the one that is open. | `src/frontend/components/ui/ListRow.tsx:13` |
| [`ListRowProps`](#interface-ListRowProps) | interface | ×0 | ×0 |  | `src/frontend/components/ui/ListRow.tsx:23-45` |

<a id="interface-ListRow"></a>

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:51-77` · function · ×3 files · ×4 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, hint, isShown = false, isMuted = false, onOpen, className }: ListRowProps)
```

<a id="interface-RowAction"></a>

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:15-21` · interface · ×2 files · ×2 uses

```tsx
export interface RowAction
```

<a id="interface-StatusCard"></a>

**`StatusCard`** · `src/frontend/components/ui/ListRow.tsx:80-82` · function · ×1 files · ×4 uses

```tsx
export function StatusCard({ name, children }: { name: string; children: ReactNode })
```

The card around a `StatusCardHead` and what belongs below it; `name` is its accessible name.

<a id="interface-StatusCardHead"></a>

**`StatusCardHead`** · `src/frontend/components/ui/ListRow.tsx:85-87` · function · ×1 files · ×2 uses

```tsx
export function StatusCardHead(row: Omit<ListRowProps, "className">)
```

The line at the top of a `StatusCard`. A child of its own, since a tree draws it as its root row.

<a id="interface-entryTitleClass"></a>

**`entryTitleClass`** · `src/frontend/components/ui/ListRow.tsx:13` · constant · ×1 files · ×1 uses

```tsx
export const entryTitleClass
```

The title of an entry in a sidebar: bright for the one that is open.

<a id="interface-ListRowProps"></a>

**`ListRowProps`** · `src/frontend/components/ui/ListRow.tsx:23-45` · interface · ×0 files · ×0 uses

```tsx
export interface ListRowProps
```
