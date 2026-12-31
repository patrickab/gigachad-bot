# `src/frontend/components/ui/CenterCard.tsx`

A full view over the center of a tab: a card of its own with the usual gap around it, which slides in from the right…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](SidePanel.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](snap-view/Stage.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoCanvas.tsx`](../../features/pi/repo-map/RepoCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CENTER_SURFACE_CLASS`](#interface-CENTER_SURFACE_CLASS) | constant | ×2 | ×2 | For the surface a card may cover, the card directly follows it. | `src/frontend/components/ui/CenterCard.tsx:11` |
| [`COVERS_CENTER_CLASS`](#interface-COVERS_CENTER_CLASS) | constant | ×1 | ×1 | Hides the surface before it. | `src/frontend/components/ui/CenterCard.tsx:13` |
| [`CenterCanvas`](#interface-CenterCanvas) | function | ×1 | ×1 | Like `CenterCard` for an endless drawing: no card, it fades in over the free middle and runs on beneath the sidebars. | `src/frontend/components/ui/CenterCard.tsx:66-77` |
| [`CenterCard`](#interface-CenterCard) | function | ×1 | ×1 | `children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it… | `src/frontend/components/ui/CenterCard.tsx:39-61` |
| [`OVER_CENTER_CLASS`](#interface-OVER_CENTER_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/CenterCard.tsx:14` |
| [`canvasFrame`](#interface-canvasFrame) | function | ×1 | ×1 | What a drawing in `region` spreads over: the whole app while it is the background of the middle, else its own box. | `src/frontend/components/ui/CenterCard.tsx:80-83` |
| [`centerCardClass`](#interface-centerCardClass) | function | ×1 | ×1 | Place of a card that is or was over the center, and what it does to the surface beneath. | `src/frontend/components/ui/CenterCard.tsx:17-21` |
| [`useLaidOver`](#interface-useLaidOver) | function | ×1 | ×1 | Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way.… | `src/frontend/components/ui/CenterCard.tsx:24-29` |

<a id="interface-CENTER_SURFACE_CLASS"></a>

**`CENTER_SURFACE_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:11` · constant · ×2 files · ×2 uses

```tsx
export const CENTER_SURFACE_CLASS
```

For the surface a card may cover, the card directly follows it.

<a id="interface-COVERS_CENTER_CLASS"></a>

**`COVERS_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:13` · constant · ×1 files · ×1 uses

```tsx
export const COVERS_CENTER_CLASS
```

Hides the surface before it.

<a id="interface-CenterCanvas"></a>

**`CenterCanvas`** · `src/frontend/components/ui/CenterCard.tsx:66-77` · function · ×1 files · ×1 uses

```tsx
export function CenterCanvas({ label, isOpen, onShut, children }: CenterViewProps)
```

Like `CenterCard` for an endless drawing: no card, it fades in over the free middle and runs on beneath the sidebars.

<a id="interface-CenterCard"></a>

**`CenterCard`** · `src/frontend/components/ui/CenterCard.tsx:39-61` · function · ×1 files · ×1 uses

```tsx
export function CenterCard({ label, isOpen, onShut, children }: CenterViewProps)
```

`children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it closes.

<a id="interface-OVER_CENTER_CLASS"></a>

**`OVER_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const OVER_CENTER_CLASS
```

<a id="interface-canvasFrame"></a>

**`canvasFrame`** · `src/frontend/components/ui/CenterCard.tsx:80-83` · function · ×1 files · ×1 uses

```tsx
export function canvasFrame(region: Element): Element
```

What a drawing in `region` spreads over: the whole app while it is the background of the middle, else its own box.

<a id="interface-centerCardClass"></a>

**`centerCardClass`** · `src/frontend/components/ui/CenterCard.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function centerCardClass({ isOver, isLaidOver, isOpen }: { isOver: boolean; isLaidOver: boolean; isOpen: boolean }): string
```

Place of a card that is or was over the center, and what it does to the surface beneath.

<a id="interface-useLaidOver"></a>

**`useLaidOver`** · `src/frontend/components/ui/CenterCard.tsx:24-29` · function · ×1 files · ×1 uses

```tsx
export function useLaidOver(isOver: boolean, isOpen: boolean): { isLaidOver: boolean; onShut: () => void }
```

Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way. `onShut` ends it.
