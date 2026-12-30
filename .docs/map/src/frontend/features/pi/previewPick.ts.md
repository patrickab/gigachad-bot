# `src/frontend/features/pi/previewPick.ts`

Pointing at an element of the preview: asks the picker script the preview gate adds to a framed page…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](PreviewBody.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](ThreadPreviewPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PickRequest`](#interface-PickRequest) | interface | ×2 | ×3 |  | `src/frontend/features/pi/previewPick.ts:24-28` |
| [`PickedElement`](#interface-PickedElement) | type | ×2 | ×2 |  | `src/frontend/features/pi/previewPick.ts:22` |
| [`pickedElementChip`](#interface-pickedElementChip) | function | ×1 | ×1 | The chip that stands for `element` in the composer, and what the agent reads in its place. | `src/frontend/features/pi/previewPick.ts:60-73` |
| [`usePreviewPick`](#interface-usePreviewPick) | function | ×1 | ×1 | Lets the user pick one element in `frame` while there is a `request`. | `src/frontend/features/pi/previewPick.ts:31-57` |

<a id="interface-PickRequest"></a>

**`PickRequest`** · `src/frontend/features/pi/previewPick.ts:24-28` · interface · ×2 files · ×3 uses

```ts
export interface PickRequest
```

<a id="interface-PickedElement"></a>

**`PickedElement`** · `src/frontend/features/pi/previewPick.ts:22` · type · ×2 files · ×2 uses

```ts
export type PickedElement
```

<a id="interface-pickedElementChip"></a>

**`pickedElementChip`** · `src/frontend/features/pi/previewPick.ts:60-73` · function · ×1 files · ×1 uses

```ts
export function pickedElementChip({ page, tag, label, text, selector, components, box, viewport }: PickedElement): { label: string; text: string }
```

The chip that stands for `element` in the composer, and what the agent reads in its place.

<a id="interface-usePreviewPick"></a>

**`usePreviewPick`** · `src/frontend/features/pi/previewPick.ts:31-57` · function · ×1 files · ×1 uses

```ts
export function usePreviewPick(frame: RefObject<HTMLIFrameElement | null>, url: string, request: PickRequest | null): void
```

Lets the user pick one element in `frame` while there is a `request`.
