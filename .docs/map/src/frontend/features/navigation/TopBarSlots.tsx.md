# `src/frontend/features/navigation/TopBarSlots.tsx`

Named places in the top bar into which a chat, editor or agent view renders its own controls.

The bar and the surface below it are separate parts of the page, so a surface's controls reach the bar through portals: the bar registers an element per slot, the surface renders into it by name.

Provides:
- Rendering into a named slot, and nothing while that slot is not mounted
- A check whether given slots exist, for layouts that place their controls elsewhere without them

Invariants:
- A slot's cleanup clears it only while its own element is still registered, so a replacement mounted earlier survives
- A new slot name goes into both the name type and the empty slot table

State:
- The registered elements per provider

Facts:
- A nested provider hides the outer slots completely, there is no fallback to them
- Without a provider every slot reads as absent and registration does nothing

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/conversation/WideModeToggle.tsx`](../conversation/WideModeToggle.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../editor/canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../factory/FactoryBoard.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InTopBar`](#interface-InTopBar) | function | ×8 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:49-52` |
| [`TopBarSlotProvider`](#interface-TopBarSlotProvider) | function | ×4 | ×10 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/features/navigation/TopBarSlots.tsx:20-28` |
| [`TopBarSlot`](#interface-TopBarSlot) | function | ×3 | ×36 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/features/navigation/TopBarSlots.tsx:31-35` |
| [`useHasTopBarSlot`](#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar. | `src/frontend/features/navigation/TopBarSlots.tsx:43-46` |
| [`useTopBarSlot`](#interface-useTopBarSlot) | function | ×2 | ×7 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:38-40` |
| [`TopBarSlotName`](#interface-TopBarSlotName) | type | ×0 | ×0 | Named places in a tab's top bar that the surface underneath renders controls into. `reasoning`, `model` and `usage`… | `src/frontend/features/navigation/TopBarSlots.tsx:5` |

<a id="interface-InTopBar"></a>

**`InTopBar`** · `src/frontend/features/navigation/TopBarSlots.tsx:49-52` · function · ×8 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

<a id="interface-TopBarSlotProvider"></a>

**`TopBarSlotProvider`** · `src/frontend/features/navigation/TopBarSlots.tsx:20-28` · function · ×4 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

<a id="interface-TopBarSlot"></a>

**`TopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:31-35` · function · ×3 files · ×36 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

<a id="interface-useHasTopBarSlot"></a>

**`useHasTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar.

<a id="interface-useTopBarSlot"></a>

**`useTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:38-40` · function · ×2 files · ×7 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

<a id="interface-TopBarSlotName"></a>

**`TopBarSlotName`** · `src/frontend/features/navigation/TopBarSlots.tsx:5` · type · ×0 files · ×0 uses

```tsx
export type TopBarSlotName
```

Named places in a tab's top bar that the surface underneath renders controls into. `reasoning`, `model` and `usage` hold a Pi tab's controls where a chat has its own.
