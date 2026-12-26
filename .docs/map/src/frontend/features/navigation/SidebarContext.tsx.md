# `src/frontend/features/navigation/SidebarContext.tsx`

Shares whether the sidebar is open and how wide it is, remembered on this device.

Besides the sidebar itself, the usage polling uses the open state to pause while nothing shows its numbers.

Consumes:
- The device settings for the collapsed flag and the width

Provides:
- One collapsed flag and width shared by every tab

State:
- Collapsed flag and width in the device settings

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/SidebarTakeover.tsx`](../../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSidebar`](#interface-useSidebar) | function | ×5 | ×5 |  | `src/frontend/features/navigation/SidebarContext.tsx:43-45` |
| [`SidebarProvider`](#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.… | `src/frontend/features/navigation/SidebarContext.tsx:23-41` |

<a id="interface-useSidebar"></a>

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:43-45` · function · ×5 files · ×5 uses

```tsx
export function useSidebar()
```

<a id="interface-SidebarProvider"></a>

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:23-41` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.
While a view has taken the sidebar over, open or shut is that view's and nothing of it is remembered.
