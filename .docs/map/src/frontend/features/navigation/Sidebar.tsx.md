# `src/frontend/features/navigation/Sidebar.tsx`

The app sidebar's always mounted frame: the panel, the file mount dialog and what must run while it is collapsed.

The sidebar is collapsed by default, and its content is expensive to load and render. This frame keeps that cost away: the content mounts on the first opening and is hidden, with its effects off, once the panel is shut again. It is rendered once and reflects the tab in front while it is open.

Consumes:
- The closing animation's end reported by the side panel, which decides when the content may be hidden
- The tab in front, handed to the content as a value

Provides:
- A collapsed sidebar that reads nothing for its content and subscribes to nothing for it
- Open folders, scroll position and multi-selection that survive closing and opening in one session
- The once-per-tab-switch retry of failed reads, also while collapsed

Invariants:
- Whatever must work with the sidebar closed lives here, not in the content
- While collapsed the content gets no new props, only the switch to hidden

State:
- Whether the content was never opened, is visible or is hidden

Facts:
- React renders hidden Activity content again on every prop or context change, so the front tab is passed as a prop and re-provided: read as a context it would render the hidden tree on every tab switch
- The content is hidden only after the closing animation, otherwise it vanishes while the card still slides
- The content is hidden instead of unmounted because unmounting loses scroll position and selection
- Focus inside the sidebar is dropped when the front tab changes, otherwise Tab and Space would act on the sidebar instead of the tabs

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](../../components/ui/snap-view/SidebarView.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](SidebarContext.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Sidebar`](#interface-Sidebar) | function | ×1 | ×1 | `cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`). | `src/frontend/features/navigation/Sidebar.tsx:33-62` |

<a id="interface-Sidebar"></a>

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:33-62` · function · ×1 files · ×1 uses

```tsx
export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean })
```

`cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`).
