# `src/frontend/components/ui/CenterCard.tsx`

A full view over the center of a tab: a card of its own with the usual gap around it, which slides in from the right…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](SidePanel.tsx.md)
- [`src/frontend/components/ui/center.ts`](center.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](snap-view/Stage.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CENTER_SURFACE_CLASS`](#interface-CENTER_SURFACE_CLASS) | constant | ×2 | ×2 | For the surface a card may cover, the card directly follows it. | `src/frontend/components/ui/CenterCard.tsx:11` |
| [`CenterCard`](#interface-CenterCard) | function | ×2 | ×4 | `children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it… | `src/frontend/components/ui/CenterCard.tsx:65-74` |
| [`COVERS_CENTER_CLASS`](#interface-COVERS_CENTER_CLASS) | constant | ×1 | ×1 | Hides the surface before it. | `src/frontend/components/ui/CenterCard.tsx:13` |
| [`OVER_CENTER_CLASS`](#interface-OVER_CENTER_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/CenterCard.tsx:14` |
| [`centerCardClass`](#interface-centerCardClass) | function | ×1 | ×1 | Place of a card that is or was over the center, and what it does to the surface beneath. | `src/frontend/components/ui/CenterCard.tsx:17-21` |
| [`useCenterCardWidth`](#interface-useCenterCardWidth) | function | ×1 | ×1 | Width of a `card` over the center, its parent. `onArrived` belongs to its `SidePanel`: from then on the card goes along… | `src/frontend/components/ui/CenterCard.tsx:32-62` |
| [`useLaidOver`](#interface-useLaidOver) | function | ×1 | ×1 | Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way.… | `src/frontend/components/ui/CenterCard.tsx:24-29` |

<a id="interface-CENTER_SURFACE_CLASS"></a>

**`CENTER_SURFACE_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:11` · constant · ×2 files · ×2 uses

```tsx
export const CENTER_SURFACE_CLASS
```

For the surface a card may cover, the card directly follows it.

<a id="interface-CenterCard"></a>

**`CenterCard`** · `src/frontend/components/ui/CenterCard.tsx:65-74` · function · ×2 files · ×4 uses

```tsx
export function CenterCard({ label, isOpen, onShut, children }: { label: string; isOpen: boolean; onShut: () => void; children: ReactNode })
```

`children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it closes.

<a id="interface-COVERS_CENTER_CLASS"></a>

**`COVERS_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:13` · constant · ×1 files · ×1 uses

```tsx
export const COVERS_CENTER_CLASS
```

Hides the surface before it.

<a id="interface-OVER_CENTER_CLASS"></a>

**`OVER_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const OVER_CENTER_CLASS
```

<a id="interface-centerCardClass"></a>

**`centerCardClass`** · `src/frontend/components/ui/CenterCard.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function centerCardClass({ isOver, isLaidOver, isOpen }: { isOver: boolean; isLaidOver: boolean; isOpen: boolean }): string
```

Place of a card that is or was over the center, and what it does to the surface beneath.

<a id="interface-useCenterCardWidth"></a>

**`useCenterCardWidth`** · `src/frontend/components/ui/CenterCard.tsx:32-62` · function · ×1 files · ×1 uses

```tsx
export function useCenterCardWidth(card: RefObject<HTMLElement | null>, isOver: boolean): { width: number; onArrived: () => void }
```

Width of a `card` over the center, its parent. `onArrived` belongs to its `SidePanel`: from then on the card goes along with the center.

<a id="interface-useLaidOver"></a>

**`useLaidOver`** · `src/frontend/components/ui/CenterCard.tsx:24-29` · function · ×1 files · ×1 uses

```tsx
export function useLaidOver(isOver: boolean, isOpen: boolean): { isLaidOver: boolean; onShut: () => void }
```

Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way. `onShut` ends it.
