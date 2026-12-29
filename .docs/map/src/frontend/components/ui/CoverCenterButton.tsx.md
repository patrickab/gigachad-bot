# `src/frontend/components/ui/CoverCenterButton.tsx`

Lets what lies in the left sidebar take the center's place, and gives it back.

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/center.ts`](center.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/components/ui/SidebarTakeover.tsx`](SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](snap-view/SidebarView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CoverCenterButton`](#interface-CoverCenterButton) | function | ×2 | ×2 | Not there while the sidebar holds a list. `button` draws it in the look of its bar. | `src/frontend/components/ui/CoverCenterButton.tsx:10-14` |

<a id="interface-CoverCenterButton"></a>

**`CoverCenterButton`** · `src/frontend/components/ui/CoverCenterButton.tsx:10-14` · function · ×2 files · ×2 uses

```tsx
export function CoverCenterButton({ button: Button }: { button: ComponentType<{ icon: LucideIcon; label: string; onClick: () => void }> })
```

Not there while the sidebar holds a list. `button` draws it in the look of its bar.
