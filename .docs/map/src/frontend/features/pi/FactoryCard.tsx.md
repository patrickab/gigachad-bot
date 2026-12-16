# `src/frontend/features/pi/FactoryCard.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCard`](#interface-FactoryCard) | function | ×2 | ×2 | A factory card (contract `cards`) drawn as the factory computed it: the factory icon, the title (attention in the… | `src/frontend/features/pi/FactoryCard.tsx:227-276` |
| [`ConventionalTitleCells`](#interface-ConventionalTitleCells) | function | ×1 | ×1 | A title's conventional prefix and text as two grid cells; the caller's grid aligns the prefix over its list. | `src/frontend/features/pi/FactoryCard.tsx:91-99` |

<a id="interface-FactoryCard"></a>

**`FactoryCard`** · `src/frontend/features/pi/FactoryCard.tsx:227-276` · function · ×2 files · ×2 uses

```tsx
export function FactoryCard({ card, onOpenFile, actions, className = "my-1" }: FactoryCardProps)
```

A factory card (contract `cards`) drawn as the factory computed it: the factory icon, the title (attention in the
warning ink, quiet muted), tag, state, progress, cost and time at the right; opened, its rows, its findings grouped by
severity and collapsed to counts, open points as a counts line under the title row, a contract's changes above its rows, its text as markdown. An attention card starts open. Nothing is derived here.
- A plan card: its landing commit under the title row; opened, its specifications, minors and summary sections.
- A card with `tasks`: its own tasks with their commits, above the rows.

<a id="interface-ConventionalTitleCells"></a>

**`ConventionalTitleCells`** · `src/frontend/features/pi/FactoryCard.tsx:91-99` · function · ×1 files · ×1 uses

```tsx
export function ConventionalTitleCells({ title }: { title: string })
```

A title's conventional prefix and text as two grid cells; the caller's grid aligns the prefix over its list.
