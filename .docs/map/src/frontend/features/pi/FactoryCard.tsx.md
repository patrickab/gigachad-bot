# `src/frontend/features/pi/FactoryCard.tsx`

Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan.

The factory computes such a card (contract `cards`) and sends it with its notices and tool results; the card of a brainstorm diff is built in the frontend instead. This component is the shared look for all of them: title with state, progress, cost and time, and when opened the tasks, specifications, changes, findings and text.

Consumes:
- A card already parsed and validated by the factory card model, which also splits its body into changes and rows and reads the point counts out of the card's rows
- The shared cost, duration and task state wordings of the factory domain
- The shared look of a merged wave's summary, defined with the factory notice rows

Provides:
- The one rendering of factory cards, with optional title row actions and opening of a finding's file at its line
- A two-cell layout for commit titles that aligns their conventional prefixes across a list

Invariants:
- Progress, cost and time are the factory's figures; the number of findings per severity is counted here
- Task states (of a task card's title and of task lines) show as the shared state words in lower case; other card kinds' states and unknown words show as sent
- A card with attention tone starts open, every other one closed
- A card without any body is a plain row that does not expand
- A summary that is a text (a merged wave's) shows whole below the title row whether the card is open or not

Facts:
- A card's `summary` has two shapes: a text for a merged wave, a list of sections for a plan, which shows only in the open card
- A card's cost is in cents while a specification's cost is in dollars; only the first is divided by 100
- Older wave-merge cards carry their commits as separate `commit` rows; consecutive ones are still merged into one commit list
- The specification list relies on CSS subgrid through every wrapper, so an added element between list and cells breaks the alignment

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCard`](#interface-FactoryCard) | function | ×2 | ×2 | A factory card (contract `cards`) drawn as the factory computed it: the factory icon, the title (attention in the… | `src/frontend/features/pi/FactoryCard.tsx:234-290` |
| [`ConventionalTitleCells`](#interface-ConventionalTitleCells) | function | ×1 | ×1 | A title's conventional prefix and text as two grid cells; the caller's grid aligns the prefix over its list. | `src/frontend/features/pi/FactoryCard.tsx:97-105` |

<a id="interface-FactoryCard"></a>

**`FactoryCard`** · `src/frontend/features/pi/FactoryCard.tsx:234-290` · function · ×2 files · ×2 uses

```tsx
export function FactoryCard({ card, onOpenFile, actions, className = "my-1" }: FactoryCardProps)
```

A factory card (contract `cards`) drawn as the factory computed it: the factory icon, the title (attention in the
warning ink, quiet muted), tag, state, progress, cost and time at the right; opened, its rows, its findings grouped by
severity and collapsed to counts, open points as a counts line under the title row, a contract's changes above its rows, its text as markdown. An attention card starts open. Nothing is derived here.
- A plan card: its landing commit under the title row; opened, its specifications, minors and summary sections.
- A merged wave's card: its summary under the title row, open or closed.
- A card with `tasks`: its own tasks with their commits, above the rows.

<a id="interface-ConventionalTitleCells"></a>

**`ConventionalTitleCells`** · `src/frontend/features/pi/FactoryCard.tsx:97-105` · function · ×1 files · ×1 uses

```tsx
export function ConventionalTitleCells({ title }: { title: string })
```

A title's conventional prefix and text as two grid cells; the caller's grid aligns the prefix over its list.
