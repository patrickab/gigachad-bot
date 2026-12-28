# `src/frontend/components/ui/ListRow.tsx`

One entry of a sidebar list on a line: state dot, title, details, and icon buttons that take the details' place on…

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
| [`ListRow`](#interface-ListRow) | function | ×3 | ×4 |  | `src/frontend/components/ui/ListRow.tsx:46-72` |
| [`RowAction`](#interface-RowAction) | interface | ×2 | ×2 |  | `src/frontend/components/ui/ListRow.tsx:11-17` |
| [`StatusCardHead`](#interface-StatusCardHead) | function | ×2 | ×2 | The line at the top of a `StatusCard`. | `src/frontend/components/ui/ListRow.tsx:80-82` |
| [`ListRowProps`](#interface-ListRowProps) | interface | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:19-40` |
| [`StatusCard`](#interface-StatusCard) | function | ×1 | ×4 | The card around a `StatusCardHead` and what belongs below it. | `src/frontend/components/ui/ListRow.tsx:75-77` |
| [`entryTitleClass`](#interface-entryTitleClass) | constant | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:9` |

<a id="interface-ListRow"></a>

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:46-72` · function · ×3 files · ×4 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, hint, isShown = false, isMuted = false, onOpen, className }: ListRowProps)
```

<a id="interface-RowAction"></a>

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:11-17` · interface · ×2 files · ×2 uses

```tsx
export interface RowAction
```

<a id="interface-StatusCardHead"></a>

**`StatusCardHead`** · `src/frontend/components/ui/ListRow.tsx:80-82` · function · ×2 files · ×2 uses

```tsx
export function StatusCardHead(row: Omit<ListRowProps, "className">)
```

The line at the top of a `StatusCard`.

<a id="interface-ListRowProps"></a>

**`ListRowProps`** · `src/frontend/components/ui/ListRow.tsx:19-40` · interface · ×1 files · ×1 uses

```tsx
export interface ListRowProps
```

<a id="interface-StatusCard"></a>

**`StatusCard`** · `src/frontend/components/ui/ListRow.tsx:75-77` · function · ×1 files · ×4 uses

```tsx
export function StatusCard({ name, children }: { name: string; children: ReactNode })
```

The card around a `StatusCardHead` and what belongs below it.

<a id="interface-entryTitleClass"></a>

**`entryTitleClass`** · `src/frontend/components/ui/ListRow.tsx:9` · constant · ×1 files · ×1 uses

```tsx
export const entryTitleClass
```
