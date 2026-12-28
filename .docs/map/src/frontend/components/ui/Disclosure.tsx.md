# `src/frontend/components/ui/Disclosure.tsx`

The app's fold-out row with a chevron, and a static row that lines up with it.

Provides:
- A row that opens and closes the content below it, which mounts only while open, so anything it loads waits until asked for
- A static row of the same alignment for where there is nothing to fold
- Hover actions beside either row, outside the toggle, whose space is reserved while hidden

State:
- Whether a row is open: the owner's `open` where given, else local state starting at `defaultOpen`; `onOpenChange` reports each toggle

Facts:
- Closing a row discards the state of its content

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
