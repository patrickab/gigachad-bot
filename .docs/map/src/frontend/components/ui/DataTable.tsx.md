# `src/frontend/components/ui/DataTable.tsx`

A sortable, filterable table over plain records, the `Table` of plugin pages (`features/plugins/hostApi.ts`).

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/plugins/hostApi.ts`](../../features/plugins/hostApi.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DataTable`](#interface-DataTable) | function | ×1 | ×1 |  | `src/frontend/components/ui/DataTable.tsx:52-111` |
| [`DataTableColumn`](#interface-DataTableColumn) | interface | ×0 | ×0 |  | `src/frontend/components/ui/DataTable.tsx:12-18` |
| [`DataTableProps`](#interface-DataTableProps) | interface | ×0 | ×0 |  | `src/frontend/components/ui/DataTable.tsx:20-29` |

<a id="interface-DataTable"></a>

**`DataTable`** · `src/frontend/components/ui/DataTable.tsx:52-111` · function · ×1 files · ×1 uses

```tsx
export function DataTable<R extends Row>({ rows, columns, sort: initialSort, filter = false, onRowClick }: DataTableProps<R>)
```

<a id="interface-DataTableColumn"></a>

**`DataTableColumn`** · `src/frontend/components/ui/DataTable.tsx:12-18` · interface · ×0 files · ×0 uses

```tsx
export interface DataTableColumn<R extends Row = Row>
```

<a id="interface-DataTableProps"></a>

**`DataTableProps`** · `src/frontend/components/ui/DataTable.tsx:20-29` · interface · ×0 files · ×0 uses

```tsx
export interface DataTableProps<R extends Row = Row>
```
