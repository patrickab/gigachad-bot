# `src/frontend/features/pi/ContextRow.tsx`

The dashed row that folds out context the harness changed or someone gave the agent, and what keeps a row at its place…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](InjectedContext.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextRow`](#interface-ContextRow) | function | ×3 | ×6 | The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content. | `src/frontend/features/pi/ContextRow.tsx:45-71` |
| [`holdInPlace`](#interface-holdInPlace) | function | ×1 | ×1 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/pi/ContextRow.tsx:15-33` |

<a id="interface-ContextRow"></a>

**`ContextRow`** · `src/frontend/features/pi/ContextRow.tsx:45-71` · function · ×3 files · ×6 uses

```tsx
export function ContextRow({ icon: Icon, label, open, onToggle, children }: ContextRowProps)
```

The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content.

<a id="interface-holdInPlace"></a>

**`holdInPlace`** · `src/frontend/features/pi/ContextRow.tsx:15-33` · function · ×1 files · ×1 uses

```tsx
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.
