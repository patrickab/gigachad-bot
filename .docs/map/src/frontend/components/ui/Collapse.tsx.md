# `src/frontend/components/ui/Collapse.tsx`

Wrapper that eases its content open and shut, the app's shared expand/collapse motion.

Consumes:
- The reduced-motion preference: with it content shows and hides at once

Provides:
- Closed content is unmounted, so its state is lost once the exit animation ends
- The shared collapse timing, for rows that animate themselves alike

Facts:
- Content already open on mount appears without animating
- Overflow is clipped only while moving: once open it is visible, so menus inside can reach past the box
- A `style` prop replaces the wrapper's own, dropping the clipping during the opening motion

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/conversation/tools/ProcessDetails.tsx`](../../features/conversation/tools/ProcessDetails.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](../../features/conversation/tools/ToolRowFrame.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](../../features/pi/FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](../../features/pi/InjectedContext.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](../../features/pi/PrunedContext.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Collapse`](#interface-Collapse) | function | ×7 | ×14 | Content that eases open and shut (height and opacity) while `open` flips, and renders nothing while closed. Content… | `src/frontend/components/ui/Collapse.tsx:18-38` |
| [`COLLAPSE_TRANSITION`](#interface-COLLAPSE_TRANSITION) | constant | ×1 | ×1 | The app's one expand/collapse motion: 0.2s ease-out. | `src/frontend/components/ui/Collapse.tsx:7` |

<a id="interface-Collapse"></a>

**`Collapse`** · `src/frontend/components/ui/Collapse.tsx:18-38` · function · ×7 files · ×14 uses

```tsx
export function Collapse({ open, children, ...props }: CollapseProps)
```

Content that eases open and shut (height and opacity) while `open` flips, and renders nothing while closed.
Content already open on mount appears at once. Plain show and hide under reduced motion. Other props go to the content's div.

<a id="interface-COLLAPSE_TRANSITION"></a>

**`COLLAPSE_TRANSITION`** · `src/frontend/components/ui/Collapse.tsx:7` · constant · ×1 files · ×1 uses

```tsx
export const COLLAPSE_TRANSITION
```

The app's one expand/collapse motion: 0.2s ease-out.
