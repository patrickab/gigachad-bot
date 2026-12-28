# `src/frontend/components/ui/ContainerCard.tsx`

A collapsible card in a board column that groups other cards, with title, progress and meta line.

Consumes:
- The shared disclosure row for opening and the elevated surface for its nesting-dependent fill

Provides:
- A card whose title row opens and closes its content
- A meta line with stage and spend that stays visible while the card is closed

Facts:
- `defaultOpen` is only the initial state, changing it later does nothing
- The meta line's left inset lines it up with the title after the chevron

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
| [`CardMeta`](#interface-CardMeta) | function | ×1 | ×1 | Renders nothing without a stage and a trailing text. | `src/frontend/components/ui/ContainerCard.tsx:10-23` |
| [`Container`](#interface-Container) | function | ×1 | ×4 | A card whose title row opens and closes its content; the meta line always shows. | `src/frontend/components/ui/ContainerCard.tsx:26-50` |

<a id="interface-CardMeta"></a>

**`CardMeta`** · `src/frontend/components/ui/ContainerCard.tsx:10-23` · function · ×1 files · ×1 uses

```tsx
export function CardMeta({ stage, trailing, trailingLabel }: {
  stage?: { label: string; failed: boolean }
  /** Shown at the right, e.g. tokens and cost. */
  trailing?: string | null
  trailingLabel: string
})
```

Renders nothing without a stage and a trailing text.

<a id="interface-Container"></a>

**`Container`** · `src/frontend/components/ui/ContainerCard.tsx:26-50` · function · ×1 files · ×4 uses

```tsx
export function Container({ label, count, meta, defaultOpen, children }: {
  label: string
  count: string
  meta: ReactNode
  defaultOpen: boolean
  children: ReactNode
})
```

A card whose title row opens and closes its content; the meta line always shows.
