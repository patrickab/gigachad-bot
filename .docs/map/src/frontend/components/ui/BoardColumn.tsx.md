# `src/frontend/components/ui/BoardColumn.tsx`

A kanban board column: a framed header with title and count over a scrolling list of cards.

Consumes:
- Cards as children that carry their own keys and motion, since the column only wraps them in the presence animation

Provides:
- Drop-target handlers can go on the whole frame or, separately, on the scrolling card list
- A footer slot below the cards that stays out of their enter and exit animation

Facts:
- The count is passed in, not derived from the cards; at zero it is hidden and the title dims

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
