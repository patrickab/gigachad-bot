# `src/frontend/components/ui/top-bar/TopBarSlots.tsx`

Named slots in a top bar: the bar registers its elements, the surface under it portals its controls into them.

## Directory

- [`src/frontend/components/ui/top-bar/`](../top-bar.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/conversation/WideModeToggle.tsx`](../../../features/conversation/WideModeToggle.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../../../features/editor/canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/CompanionCanvas.tsx`](../../../features/editor/canvas/CompanionCanvas.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../../../features/workbench/WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InTopBar`](#interface-InTopBar) | function | ×8 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:53-56` |
| [`TopBarSlotProvider`](#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:24-32` |
| [`TopBarSlot`](#interface-TopBarSlot) | function | ×4 | ×44 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:35-39` |
| [`useTopBarSlot`](#interface-useTopBarSlot) | function | ×3 | ×9 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:42-44` |
| [`useHasTopBarSlot`](#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:47-50` |
| [`TopBarSlotName`](#interface-TopBarSlotName) | type | ×0 | ×0 | Named places in a tab's top bar that the surface underneath renders controls into. `reasoning`, `model` and `usage`… | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:9` |

<a id="interface-InTopBar"></a>

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:53-56` · function · ×8 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

<a id="interface-TopBarSlotProvider"></a>

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:24-32` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

<a id="interface-TopBarSlot"></a>

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:35-39` · function · ×4 files · ×44 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

<a id="interface-useTopBarSlot"></a>

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:42-44` · function · ×3 files · ×9 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

<a id="interface-useHasTopBarSlot"></a>

**`useHasTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:47-50` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar.

<a id="interface-TopBarSlotName"></a>

**`TopBarSlotName`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:9` · type · ×0 files · ×0 uses

```tsx
export type TopBarSlotName
```

Named places in a tab's top bar that the surface underneath renders controls into. `reasoning`, `model` and `usage` hold a Pi tab's controls where a chat has its own.
