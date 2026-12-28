# `src/frontend/components/ui/DataTable.tsx`

Sortable, filterable table over plain records, offered to plugin pages as their table.

Consumes:
- Rows as flat records; columns are derived from their keys when none are given

Provides:
- Column sorting by header click, an optional text filter, and rows that open by click or Enter

Invariants:
- The props are a contract with plugins already written: add to them, never rename
- Missing values (null, undefined, empty text) sort last in both directions

State:
- Sort order and filter text, local to the mounted table

Facts:
- The `sort` prop is only the initial order
- Filter and sort work on the values, not on what a column's custom renderer draws; the filter matches their default text, with decimals rounded to five digits
- Rows are keyed by position, so stateful cell content does not follow its row when sorting

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](../../features/plugins/hostApi.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DataTable`](#interface-DataTable) | function | ×2 | ×2 |  | `src/frontend/components/ui/DataTable.tsx:51-110` |
| [`DataTableColumn`](#interface-DataTableColumn) | interface | ×1 | ×2 | Plugins written by users pass these props and columns: add, never rename | `src/frontend/components/ui/DataTable.tsx:11-17` |
| [`DataTableProps`](#interface-DataTableProps) | interface | ×0 | ×0 |  | `src/frontend/components/ui/DataTable.tsx:19-28` |

<a id="interface-DataTable"></a>

**`DataTable`** · `src/frontend/components/ui/DataTable.tsx:51-110` · function · ×2 files · ×2 uses

```tsx
export function DataTable<R extends Row>({ rows, columns, sort: initialSort, filter = false, onRowClick }: DataTableProps<R>)
```

<a id="interface-DataTableColumn"></a>

**`DataTableColumn`** · `src/frontend/components/ui/DataTable.tsx:11-17` · interface · ×1 files · ×2 uses

```tsx
export interface DataTableColumn<R extends Row = Row>
```

Plugins written by users pass these props and columns: add, never rename

<a id="interface-DataTableProps"></a>

**`DataTableProps`** · `src/frontend/components/ui/DataTable.tsx:19-28` · interface · ×0 files · ×0 uses

```tsx
export interface DataTableProps<R extends Row = Row>
```
