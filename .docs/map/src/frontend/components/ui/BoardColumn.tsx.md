# `src/frontend/components/ui/BoardColumn.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ElevatedContainer.tsx`](ElevatedContainer.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BoardColumn`](#interface-BoardColumn) | function | ×2 | ×4 | Kanban column: an elevated frame with a quiet title, its count (hidden and the title dimmed when empty) and an optional… | `src/frontend/components/ui/BoardColumn.tsx:28-48` |

<a id="interface-BoardColumn"></a>

**`BoardColumn`** · `src/frontend/components/ui/BoardColumn.tsx:28-48` · function · ×2 files · ×4 uses

```tsx
export function BoardColumn({ title, titleAs: Title = "span", count, countExtra, marker, action, bodyProps, children, footer, className, ...frameProps }: BoardColumnProps)
```

Kanban column: an elevated frame with a quiet title, its count (hidden and the title dimmed when empty) and an optional action over a scrolling card list.
