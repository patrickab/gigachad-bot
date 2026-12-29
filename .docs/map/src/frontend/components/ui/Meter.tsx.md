# `src/frontend/components/ui/Meter.tsx`

Thin progress bar filled to a given percentage.

Provides:
- A bar capped at 100 percent

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Meter`](#interface-Meter) | function | ×2 | ×2 | Hairline bar filled to `percent`, at most to its end. | `src/frontend/components/ui/Meter.tsx:2-6` |

<a id="interface-Meter"></a>

**`Meter`** · `src/frontend/components/ui/Meter.tsx:2-6` · function · ×2 files · ×2 uses

```tsx
export function Meter({ percent }: { percent: number })
```

Hairline bar filled to `percent`, at most to its end.
