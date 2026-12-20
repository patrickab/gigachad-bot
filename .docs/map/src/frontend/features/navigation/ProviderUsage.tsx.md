# `src/frontend/features/navigation/ProviderUsage.tsx`

The sidebar's provider usage meters and the five-minute poll that keeps them current.

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](SidebarContext.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](UsageDashboard.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProviderUsage`](#interface-ProviderUsage) | function | ×1 | ×1 | Subscription usage with muted meters, expandable for other limits and reset times. | `src/frontend/features/navigation/ProviderUsage.tsx:84-133` |
| [`ProviderUsagePoll`](#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:77-81` |
| [`formatReset`](#interface-formatReset) | function | ×0 | ×0 |  | `src/frontend/features/navigation/ProviderUsage.tsx:19-25` |

<a id="interface-ProviderUsage"></a>

**`ProviderUsage`** · `src/frontend/features/navigation/ProviderUsage.tsx:84-133` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsage()
```

Subscription usage with muted meters, expandable for other limits and reset times.

<a id="interface-ProviderUsagePoll"></a>

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:77-81` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

<a id="interface-formatReset"></a>

**`formatReset`** · `src/frontend/features/navigation/ProviderUsage.tsx:19-25` · function · ×0 files · ×0 uses

```tsx
export function formatReset(minutes: number): string
```
