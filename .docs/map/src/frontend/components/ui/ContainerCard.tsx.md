# `src/frontend/components/ui/ContainerCard.tsx`

A collapsible card in a board column that groups other cards, with title, progress, description and meta line.

Consumes:
- The shared disclosure row for opening and the elevated surface for its nesting-dependent fill

Provides:
- Description and meta line stay visible while the card is closed; only the children fold away
- Without children the title row opens a detail elsewhere instead of folding when given `onSelect`, else it is static

Facts:
- `defaultOpen` is only the initial state, changing it later does nothing
- Meta and description share a left inset that lines them up with the title after the chevron

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](Disclosure.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](ElevatedContainer.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/WaveTree.tsx`](../../features/factory/WaveTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CardMeta`](#interface-CardMeta) | function | ×1 | ×1 | A container's meta line: its stage and spend on a quiet line under the title and the description toggle. | `src/frontend/components/ui/ContainerCard.tsx:9-25` |
| [`Container`](#interface-Container) | function | ×1 | ×4 | A card-shaped container in a column. Top to bottom: the title row (a button that opens and closes the container: title… | `src/frontend/components/ui/ContainerCard.tsx:31-75` |

<a id="interface-CardMeta"></a>

**`CardMeta`** · `src/frontend/components/ui/ContainerCard.tsx:9-25` · function · ×1 files · ×1 uses

```tsx
export function CardMeta({ stage, lead, trailing, trailingLabel }: {
  stage?: { label: string; failed: boolean }
  /** What kind the card is, before the stage. */
  lead?: ReactNode
  /** Preformatted spend at the right, e.g. tokens and cost. */
  trailing?: string | null
  trailingLabel: string
})
```

A container's meta line: its stage and spend on a quiet line under the title and the description toggle.

<a id="interface-Container"></a>

**`Container`** · `src/frontend/components/ui/ContainerCard.tsx:31-75` · function · ×1 files · ×4 uses

```tsx
export function Container({ label, icon, count, description, meta, defaultOpen, actions, aside, className, onSelect, children }: {
  label: string
  /** Indicator above the title, e.g. what kind of thing the card is. */
  icon?: ReactNode
  count: string
  description: ReactNode
  meta: ReactNode
  defaultOpen: boolean
  /** Controls at the title row's right, shown on hover or focus. */
  actions?: ReactNode
  /** Drawn under the title row, e.g. a delete confirmation. */
  aside?: ReactNode
  className?: string
  /** Without `children`: the title row is a button that calls it, e.g. to open a detail elsewhere. */
  onSelect?: () => void
  children?: ReactNode
})
```

A card-shaped container in a column. Top to bottom: the title row (a button that opens and closes the container:
title left, truncating, `count` right), the description toggle, the meta line, then while open its content.
