# `src/frontend/features/navigation/SidebarContext.tsx`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSidebar`](#interface-useSidebar) | function | ×4 | ×4 |  | `src/frontend/features/navigation/SidebarContext.tsx:31-33` |
| [`SidebarProvider`](#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab. | `src/frontend/features/navigation/SidebarContext.tsx:17-29` |

<a id="interface-useSidebar"></a>

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:31-33` · function · ×4 files · ×4 uses

```tsx
export function useSidebar()
```

<a id="interface-SidebarProvider"></a>

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:17-29` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab.
