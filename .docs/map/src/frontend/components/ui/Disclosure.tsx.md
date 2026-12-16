# `src/frontend/components/ui/Disclosure.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/ContainerCard.tsx`](ContainerCard.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](../../features/factory/WaveTree.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../../features/pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](../../features/pi/FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../features/pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Disclosure`](#interface-Disclosure) | function | ×6 | ×22 | A row that opens and closes the content below it: a chevron that turns, `aria-expanded`, a keyboard focus ring. The… | `src/frontend/components/ui/Disclosure.tsx:46-81` |

<a id="interface-Disclosure"></a>

**`Disclosure`** · `src/frontend/components/ui/Disclosure.tsx:46-81` · function · ×6 files · ×22 uses

```tsx
export function Disclosure({ summary, icon: Icon, actions, defaultOpen = false, summaryClassName, between, children, onSelect, className, contentClassName }: DisclosureProps)
```

A row that opens and closes the content below it: a chevron that turns, `aria-expanded`, a keyboard focus ring.
The content mounts only while open, so what it loads waits until asked for.
