# `src/frontend/components/ui/top-bar/TopBarSlots.tsx`

Named places in a top bar into which the screen below renders its controls.

Provides:
- A slot provider, slot registration and rendering into a slot by name

Facts:
- A new slot name is added to the name type and the empty slot table
- Content inside a provider sees only the slots registered inside it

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
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../../../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../../../features/workbench/WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InTopBar`](#interface-InTopBar) | function | ×9 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` |
| [`TopBarSlot`](#interface-TopBarSlot) | function | ×6 | ×46 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` |
| [`TopBarSlotProvider`](#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of slots: what lies inside sees only the slots registered inside. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` |
| [`useTopBarSlot`](#interface-useTopBarSlot) | function | ×3 | ×10 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` |
| [`useHasTopBarSlot`](#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` |
| [`TopBarSlotName`](#interface-TopBarSlotName) | type | ×0 | ×0 |  | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:5` |

<a id="interface-InTopBar"></a>

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` · function · ×9 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

<a id="interface-TopBarSlot"></a>

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` · function · ×6 files · ×46 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

<a id="interface-TopBarSlotProvider"></a>

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of slots: what lies inside sees only the slots registered inside.

<a id="interface-useTopBarSlot"></a>

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` · function · ×3 files · ×10 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

<a id="interface-useHasTopBarSlot"></a>

**`useHasTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot.

<a id="interface-TopBarSlotName"></a>

**`TopBarSlotName`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:5` · type · ×0 files · ×0 uses

```tsx
export type TopBarSlotName
```
