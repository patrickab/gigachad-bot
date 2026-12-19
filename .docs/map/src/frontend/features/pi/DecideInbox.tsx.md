# `src/frontend/features/pi/DecideInbox.tsx`

The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInbox`](#interface-DecideInbox) | function | ×1 | ×1 | The inbox's rows, in the model's order. | `src/frontend/features/pi/DecideInbox.tsx:46-56` |

<a id="interface-DecideInbox"></a>

**`DecideInbox`** · `src/frontend/features/pi/DecideInbox.tsx:46-56` · function · ×1 files · ×1 uses

```tsx
export function DecideInbox({ items, brainstorm, expandedId, onToggle, onOpenPlan }: DecideInboxProps)
```

The inbox's rows, in the model's order.
