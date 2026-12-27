# `src/frontend/features/navigation/ProviderUsage.tsx`

Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset.

Each available account shows its main limit, where it has one, as a meter and expands to all limits. The section also opens the usage dashboard with token and cost history. A separate poll component, mounted once by the app shell, keeps the numbers current.

Consumes:
- The shared provider usage resource, whose reports hold limit windows with percent and reset time
- The sidebar's collapsed flag, host access and the device setting for whether the section is expanded

Provides:
- A five-minute refresh of provider usage while the sidebar is open, also while the page is hidden
- Manual refresh and the entry to the usage dashboard
- The Claude account chooser under the Anthropic row for logins with host access

Invariants:
- The poll component must be mounted once: the section itself loads usage only through its refresh button

State:
- Whether the section is expanded is a device setting; expanded accounts and the open dashboard are local

Facts:
- A weekly limit never replaces a missing 5-hour one in the headline, because Anthropic omits the 5-hour window while no session runs
- The headline is the lowest main-limit percentage among the available accounts, not a total
- With host access and no Anthropic report a stand-in row is added, so an account can still be chosen
- The section renders nothing when there are no accounts and loading did not fail
- A failed load shows here as unavailable and not in the startup error banner

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/Meter.tsx`](../../components/ui/Meter.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](ClaudeAccounts.tsx.md)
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
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProviderUsage`](#interface-ProviderUsage) | function | ×1 | ×1 | Subscription usage with muted meters, expandable for other limits and reset times. | `src/frontend/features/navigation/ProviderUsage.tsx:93-145` |
| [`ProviderUsagePoll`](#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:86-90` |
| [`formatReset`](#interface-formatReset) | function | ×0 | ×0 |  | `src/frontend/features/navigation/ProviderUsage.tsx:30-36` |

<a id="interface-ProviderUsage"></a>

**`ProviderUsage`** · `src/frontend/features/navigation/ProviderUsage.tsx:93-145` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsage()
```

Subscription usage with muted meters, expandable for other limits and reset times.

<a id="interface-ProviderUsagePoll"></a>

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:86-90` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

<a id="interface-formatReset"></a>

**`formatReset`** · `src/frontend/features/navigation/ProviderUsage.tsx:30-36` · function · ×0 files · ×0 uses

```tsx
export function formatReset(minutes: number): string
```
