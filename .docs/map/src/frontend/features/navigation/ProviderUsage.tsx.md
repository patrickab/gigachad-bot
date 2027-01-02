# `src/frontend/features/navigation/ProviderUsage.tsx`

Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset.

Each provider shows a meter and percentage per limit; a card with the reset times and API credits opens when a mouse rests on a percentage, or on a click, tap or Enter on the meters. The section also opens the usage dashboard with token and cost history. A separate poll component, mounted once by the app shell, keeps the numbers current.

Consumes:
- The shared provider usage resource, whose reports hold limit windows with percent and reset time
- The sidebar's collapsed flag, host access and the device setting for whether the section is expanded
- Claude API keys' credits, for host access, shown as one more limit of the Anthropic row

Provides:
- A five-minute refresh of provider usage while the sidebar is open, also while the page is hidden
- Manual refresh and the entry to the usage dashboard
- The Claude account chooser beside the Anthropic row's name for logins with host access

Invariants:
- The poll component must be mounted once: the section itself loads usage only through its refresh button

State:
- Whether the section is expanded is a device setting; the open dashboard and the open reset card are local

Facts:
- Previews and agents' browsers show and poll nothing, because Anthropic refuses usage lookups that come too often
- With host access and reports that lack Anthropic a stand-in row is added, so an account can still be chosen
- The section renders nothing when the reports are empty and loading did not fail
- A failed load shows here as unavailable, as the resource is read quietly
- The API limit sums all accounts and counts only gigachad's own calls, as Anthropic does not tell the balance; an exhausted account counts as fully spent
- The Anthropic row reloads accounts and key credits every five minutes and with each changed report, because Pi switches accounts by itself
- The reset card is a user-approved exception to the UI guide's rule against hover tooltips
- Refresh and dashboard buttons show on hover or focus with a mouse and stay visible without hover

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/Meter.tsx`](../../components/ui/Meter.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](SidebarContext.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](UsageDashboard.tsx.md)
- [`src/frontend/features/navigation/formatReset.ts`](formatReset.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](../../lib/perf/requestHeaders.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProviderUsage`](#interface-ProviderUsage) | function | ×1 | ×1 | Shows what `ProviderUsagePoll` loads. | `src/frontend/features/navigation/ProviderUsage.tsx:176-220` |
| [`ProviderUsagePoll`](#interface-ProviderUsagePoll) | function | ×1 | ×1 | Keeps the usage current while the sidebar is open. Mount it once. | `src/frontend/features/navigation/ProviderUsage.tsx:168-173` |

<a id="interface-ProviderUsage"></a>

**`ProviderUsage`** · `src/frontend/features/navigation/ProviderUsage.tsx:176-220` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsage()
```

Shows what `ProviderUsagePoll` loads.

<a id="interface-ProviderUsagePoll"></a>

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:168-173` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Keeps the usage current while the sidebar is open. Mount it once.
