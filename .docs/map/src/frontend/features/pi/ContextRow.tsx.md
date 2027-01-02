# `src/frontend/features/pi/ContextRow.tsx`

The dashed row that folds out context the harness changed or someone gave the agent.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/threads/holdInPlace.ts`](../threads/holdInPlace.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](InjectedContext.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextRow`](#interface-ContextRow) | function | ×3 | ×6 | The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content. | `src/frontend/features/pi/ContextRow.tsx:20-46` |

<a id="interface-ContextRow"></a>

**`ContextRow`** · `src/frontend/features/pi/ContextRow.tsx:20-46` · function · ×3 files · ×6 uses

```tsx
export function ContextRow({ icon: Icon, label, open, onToggle, children }: ContextRowProps)
```

The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content.
