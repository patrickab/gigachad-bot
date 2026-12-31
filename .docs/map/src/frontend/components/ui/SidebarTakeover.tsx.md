# `src/frontend/components/ui/SidebarTakeover.tsx`

Lets the view in front fill the app's left sidebar while it is on screen, e.g. a diff with its file list.

Consumes:
- A mounted sidebar that offers itself

Provides:
- A claim on the sidebar with open and covering state, its slot and its content bar
- Uncovering a claimed sidebar

Invariants:
- `onClose` given to the claim is stable

State:
- The current claim and the number of mounted sidebars, in module stores

Facts:
- Release waits 60 ms so that the navigation does not flash between two claiming views
- The user's own open or shut setting is untouched while a view claims the sidebar
- Scroll positions are saved when the content leaves the page, as the browser forgets them

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/CoverCenterButton.tsx`](CoverCenterButton.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/center.ts`](center.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](snap-view/sidebarTools.ts.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sidebarTakeover`](#interface-sidebarTakeover) | constant | ×4 | ×9 |  | `src/frontend/components/ui/SidebarTakeover.tsx:28` |
| [`SidebarTakeoverContent`](#interface-SidebarTakeoverContent) | function | ×2 | ×4 | `children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation. | `src/frontend/components/ui/SidebarTakeover.tsx:129-149` |
| [`uncoverSidebar`](#interface-uncoverSidebar) | function | ×2 | ×2 | Opens a claimed sidebar on what lies under the claimed content. | `src/frontend/components/ui/SidebarTakeover.tsx:48-50` |
| [`useSidebarTakeover`](#interface-useSidebarTakeover) | function | ×2 | ×2 | Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it… | `src/frontend/components/ui/SidebarTakeover.tsx:77-104` |
| [`SidebarTakeoverSlot`](#interface-SidebarTakeoverSlot) | function | ×1 | ×1 |  | `src/frontend/components/ui/SidebarTakeover.tsx:119-126` |
| [`useOffersSidebar`](#interface-useOffersSidebar) | function | ×1 | ×1 | Makes the sidebar claimable while the calling component, which draws it, is mounted. | `src/frontend/components/ui/SidebarTakeover.tsx:53-58` |
| [`SidebarClaim`](#interface-SidebarClaim) | interface | ×0 | ×0 |  | `src/frontend/components/ui/SidebarTakeover.tsx:19-26` |

<a id="interface-sidebarTakeover"></a>

**`sidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:28` · constant · ×4 files · ×9 uses

```tsx
export const sidebarTakeover
```

<a id="interface-SidebarTakeoverContent"></a>

**`SidebarTakeoverContent`** · `src/frontend/components/ui/SidebarTakeover.tsx:129-149` · function · ×2 files · ×4 uses

```tsx
export function SidebarTakeoverContent({ claim, title, detail, children }: {
  claim: SidebarClaim
  title: string
  /** Quiet second line, e.g. the branch. */
  detail?: string
  children: ReactNode
})
```

`children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation.

<a id="interface-uncoverSidebar"></a>

**`uncoverSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:48-50` · function · ×2 files · ×2 uses

```tsx
export function uncoverSidebar()
```

Opens a claimed sidebar on what lies under the claimed content.

<a id="interface-useSidebarTakeover"></a>

**`useSidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:77-104` · function · ×2 files · ×2 uses

```tsx
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, holds: SidebarClaim["holds"], onClose?: () => void, reservedWidth = 0): SidebarClaim | null
```

Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view.

<a id="interface-SidebarTakeoverSlot"></a>

**`SidebarTakeoverSlot`** · `src/frontend/components/ui/SidebarTakeover.tsx:119-126` · function · ×1 files · ×1 uses

```tsx
export function SidebarTakeoverSlot({ host }: { host: HTMLElement })
```

<a id="interface-useOffersSidebar"></a>

**`useOffersSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:53-58` · function · ×1 files · ×1 uses

```tsx
export function useOffersSidebar()
```

Makes the sidebar claimable while the calling component, which draws it, is mounted.

<a id="interface-SidebarClaim"></a>

**`SidebarClaim`** · `src/frontend/components/ui/SidebarTakeover.tsx:19-26` · interface · ×0 files · ×0 uses

```tsx
export interface SidebarClaim extends Shown
```
