# `src/frontend/features/navigation/Sidebar.tsx`

The app sidebar's always mounted frame: the panel, what covers the navigation and the file mount dialog.

The sidebar is collapsed by default, and its content is expensive to load and render. This frame keeps that cost away: the content mounts on the first opening and is hidden, with its effects off, once the panel is shut again or covered.

Consumes:
- The closing animation's end reported by the side panel, which decides when the content may be hidden
- The tab in front, handed to the content as a value
- A `cover` element from the caller, such as a docked mode

Provides:
- A collapsed sidebar that reads nothing for its content
- A cover that takes the content's place: the navigation with the session inbox is then hidden, not unmounted
- Open folders, scroll position and multi-selection that survive closing and opening
- The once-per-tab-switch retry of failed reads, also while collapsed

Invariants:
- Whatever must work with the sidebar closed lives here, not in the content
- While collapsed the content gets no new props, only the switch to hidden

State:
- Whether the content was never opened, is visible or is hidden

Facts:
- React renders hidden Activity content again on every prop or context change, so the front tab is passed as a prop and re-provided
- The content is hidden only after the closing animation, otherwise it vanishes while the card still slides
- Focus inside the sidebar is dropped when the front tab changes, otherwise Tab and Space would act on the sidebar instead of the tabs
- The panel is told it takes its room from the center unless it covers the center, so a view over the center can size itself for where the sidebar will end up
- The callback that opens the file mount dialog is kept stable: the content memoises its tree on it, so that a tab switch does not build every row again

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
| [`Sidebar`](#interface-Sidebar) | function | ×1 | ×1 | `cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`). | `src/frontend/features/navigation/Sidebar.tsx:33-63` |

<a id="interface-Sidebar"></a>

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:33-63` · function · ×1 files · ×1 uses

```tsx
export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean })
```

`cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`).
