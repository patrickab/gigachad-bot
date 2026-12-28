# `src/frontend/components/ui/Disclosure.tsx`

A row with a chevron that opens and closes the content below it.

Provides:
- Content mounts only while open, so anything it loads waits until asked for
- A static or clickable row of the same alignment when there is no content to fold
- Hover actions beside the row, outside the toggle, whose space is always reserved

State:
- Whether it is open: local, starting at `defaultOpen`, unless the owner passes `open` and follows `onOpenChange`

Facts:
- Only omitted (undefined) children make the row static: null children still give it a toggle

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/ContainerCard.tsx`](ContainerCard.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](Library.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../../features/pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](../../features/pi/FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](../../features/pi/FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../features/pi/FactoryTool.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Disclosure`](#interface-Disclosure) | function | ×11 | ×32 | A row that opens and closes the content below it: a chevron that turns, `aria-expanded`, a keyboard focus ring. The… | `src/frontend/components/ui/Disclosure.tsx:52-91` |

<a id="interface-Disclosure"></a>

**`Disclosure`** · `src/frontend/components/ui/Disclosure.tsx:52-91` · function · ×11 files · ×32 uses

```tsx
export function Disclosure({ summary, icon: Icon, actions, defaultOpen = false, onOpenChange, summaryClassName, between, children, onSelect, className, contentClassName }: DisclosureProps)
```

A row that opens and closes the content below it: a chevron that turns, `aria-expanded`, a keyboard focus ring.
The content mounts only while open, so what it loads waits until asked for.
