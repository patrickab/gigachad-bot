# `src/frontend/components/ui/SidebarTakeover.tsx`

Lets the view in front fill the app's left sidebar while it shows, e.g. a diff with its changed files.

Consumes:
- An IntersectionObserver to tell whether the claiming view is on screen
- The sidebar component announcing that it exists

Provides:
- A claim with its own open state and the slot the content's DOM is moved into

State:
- The current claim in a module store; scroll positions of taken-out content in a weak map

Facts:
- A released claim is cleared only after 60 ms, so the navigation does not flash while another view claims
- A shut panel's content still intersects with no area, so the ratio decides

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](PanelToggleButton.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](snap-view/sidebarTools.ts.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sidebarTakeover`](#interface-sidebarTakeover) | constant | ×3 | ×5 |  | `src/frontend/components/ui/SidebarTakeover.tsx:24` |
| [`uncoverSidebar`](#interface-uncoverSidebar) | function | ×2 | ×2 | Opens a claimed sidebar on what lies under the claimed content, e.g. for a view just docked there. | `src/frontend/components/ui/SidebarTakeover.tsx:44-46` |
| [`SidebarTakeoverContent`](#interface-SidebarTakeoverContent) | function | ×1 | ×2 | `children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation. | `src/frontend/components/ui/SidebarTakeover.tsx:126-144` |
| [`SidebarTakeoverSlot`](#interface-SidebarTakeoverSlot) | function | ×1 | ×1 | The claimed content's place in the sidebar. | `src/frontend/components/ui/SidebarTakeover.tsx:116-123` |
| [`useOffersSidebar`](#interface-useOffersSidebar) | function | ×1 | ×1 | Says that the app's sidebar is there to be claimed, for the component that draws it. | `src/frontend/components/ui/SidebarTakeover.tsx:49-54` |
| [`useSidebarTakeover`](#interface-useSidebarTakeover) | function | ×1 | ×1 | The sidebar claimed while `view` is on screen and `isInFront`, null where the app has none. With `onClose` (keep it… | `src/frontend/components/ui/SidebarTakeover.tsx:73-100` |
| [`SidebarClaim`](#interface-SidebarClaim) | interface | ×0 | ×0 |  | `src/frontend/components/ui/SidebarTakeover.tsx:19-22` |

<a id="interface-sidebarTakeover"></a>

**`sidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:24` · constant · ×3 files · ×5 uses

```tsx
export const sidebarTakeover
```

<a id="interface-uncoverSidebar"></a>

**`uncoverSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:44-46` · function · ×2 files · ×2 uses

```tsx
export function uncoverSidebar()
```

Opens a claimed sidebar on what lies under the claimed content, e.g. for a view just docked there.

<a id="interface-SidebarTakeoverContent"></a>

**`SidebarTakeoverContent`** · `src/frontend/components/ui/SidebarTakeover.tsx:126-144` · function · ×1 files · ×2 uses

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

<a id="interface-SidebarTakeoverSlot"></a>

**`SidebarTakeoverSlot`** · `src/frontend/components/ui/SidebarTakeover.tsx:116-123` · function · ×1 files · ×1 uses

```tsx
export function SidebarTakeoverSlot({ host }: { host: HTMLElement })
```

The claimed content's place in the sidebar.

<a id="interface-useOffersSidebar"></a>

**`useOffersSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:49-54` · function · ×1 files · ×1 uses

```tsx
export function useOffersSidebar()
```

Says that the app's sidebar is there to be claimed, for the component that draws it.

<a id="interface-useSidebarTakeover"></a>

**`useSidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:73-100` · function · ×1 files · ×1 uses

```tsx
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, onClose?: () => void): SidebarClaim | null
```

The sidebar claimed while `view` is on screen and `isInFront`, null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view instead of only hiding the content.

<a id="interface-SidebarClaim"></a>

**`SidebarClaim`** · `src/frontend/components/ui/SidebarTakeover.tsx:19-22` · interface · ×0 files · ×0 uses

```tsx
export interface SidebarClaim extends Shown
```
