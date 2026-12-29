# `src/frontend/features/workbench/useScaledWhileResizing.ts`

Keeps a drag smooth: a part of the workbench is only scaled while its place changes size, and laid out anew once on…

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/center.ts`](../../components/ui/center.ts.md)

## Imported by

- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FILLED_HEIGHT`](#interface-FILLED_HEIGHT) | constant | ×1 | ×1 | The height a scaled part needs to fill its place, for content that scrolls. Unset while nothing is dragged. | `src/frontend/features/workbench/useScaledWhileResizing.ts:8` |
| [`useScaledWhileResizing`](#interface-useScaledWhileResizing) | function | ×1 | ×1 | Hold `box` at its size during a drag and scale it to its parent's width. Neither the PDF nor Neovim's grid sees the… | `src/frontend/features/workbench/useScaledWhileResizing.ts:11-45` |

<a id="interface-FILLED_HEIGHT"></a>

**`FILLED_HEIGHT`** · `src/frontend/features/workbench/useScaledWhileResizing.ts:8` · constant · ×1 files · ×1 uses

```ts
export const FILLED_HEIGHT
```

The height a scaled part needs to fill its place, for content that scrolls. Unset while nothing is dragged.

<a id="interface-useScaledWhileResizing"></a>

**`useScaledWhileResizing`** · `src/frontend/features/workbench/useScaledWhileResizing.ts:11-45` · function · ×1 files · ×1 uses

```ts
export function useScaledWhileResizing(box: RefObject<HTMLElement | null>, isEnabled: boolean)
```

Hold `box` at its size during a drag and scale it to its parent's width. Neither the PDF nor Neovim's grid sees the sizes in between.
