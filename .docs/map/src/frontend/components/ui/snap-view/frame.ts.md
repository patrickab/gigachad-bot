# `src/frontend/components/ui/snap-view/frame.ts`

Shared sizes and styles of a floating view's frame.

Provides:
- Resize tick path, corner radius, bar height and the card style

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imported by

- [`src/frontend/components/ui/snap-view/Ledge.tsx`](Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../../../features/editor/canvas/attachments/CanvasFrameView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FRAME_RESIZE_TICKS`](#interface-FRAME_RESIZE_TICKS) | constant | ×2 | ×2 | SVG path of the resize ticks, in a 16 px box at the bottom right. | `src/frontend/components/ui/snap-view/frame.ts:3` |
| [`LANDING_CLASS`](#interface-LANDING_CLASS) | constant | ×2 | ×3 | The shape shown where a dragged view would land. | `src/frontend/components/ui/snap-view/frame.ts:7` |
| [`BAR_PX`](#interface-BAR_PX) | constant | ×1 | ×5 |  | `src/frontend/components/ui/snap-view/frame.ts:9` |
| [`FRAME_RADIUS_PX`](#interface-FRAME_RADIUS_PX) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/frame.ts:4` |
| [`VIEW_CARD_CLASS`](#interface-VIEW_CARD_CLASS) | constant | ×1 | ×2 | The card of bar and content. It has the color of a document page, so a page in it needs no card of its own. | `src/frontend/components/ui/snap-view/frame.ts:11` |

<a id="interface-FRAME_RESIZE_TICKS"></a>

**`FRAME_RESIZE_TICKS`** · `src/frontend/components/ui/snap-view/frame.ts:3` · constant · ×2 files · ×2 uses

```ts
export const FRAME_RESIZE_TICKS
```

SVG path of the resize ticks, in a 16 px box at the bottom right.

<a id="interface-LANDING_CLASS"></a>

**`LANDING_CLASS`** · `src/frontend/components/ui/snap-view/frame.ts:7` · constant · ×2 files · ×3 uses

```ts
export const LANDING_CLASS
```

The shape shown where a dragged view would land.

<a id="interface-BAR_PX"></a>

**`BAR_PX`** · `src/frontend/components/ui/snap-view/frame.ts:9` · constant · ×1 files · ×5 uses

```ts
export const BAR_PX
```

<a id="interface-FRAME_RADIUS_PX"></a>

**`FRAME_RADIUS_PX`** · `src/frontend/components/ui/snap-view/frame.ts:4` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RADIUS_PX
```

<a id="interface-VIEW_CARD_CLASS"></a>

**`VIEW_CARD_CLASS`** · `src/frontend/components/ui/snap-view/frame.ts:11` · constant · ×1 files · ×2 uses

```ts
export const VIEW_CARD_CLASS
```

The card of bar and content. It has the color of a document page, so a page in it needs no card of its own.
