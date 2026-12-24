# `src/frontend/features/pi/FactoryRelease.tsx`

Indicator in the factory panel that the running factory is behind its master branch, with a button to promote it.

The factory runs from a promoted release, not straight from its repository's master. This wraps the panel's tab row: it stays unchanged while the release is current and turns warm with a promote button when commits are waiting.

Consumes:
- The factory's release status and promote actions, always for the factory's own repository rather than the session's

Provides:
- A wrapper around the panel's tab row that polls while mounted

Invariants:
- The button promotes only when the status allows it; otherwise its tooltip gives the reason
- A refused promotion, a failed one with its log path, and an unreadable status are all shown
- A promotion's outcome shows only if this panel started it or saw it running

State:
- Latest status and whether a promotion was watched, in component state; polled every 30 seconds, every 3 while promoting

Facts:
- After a successful promotion open Pi sessions still need /reload to use the new release
- The button uses aria-disabled instead of disabled and guards its click handler, so removing that guard would let a blocked promotion through

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryReleaseRow`](#interface-FactoryReleaseRow) | function | ×1 | ×2 | The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master. | `src/frontend/features/pi/FactoryRelease.tsx:63-92` |

<a id="interface-FactoryReleaseRow"></a>

**`FactoryReleaseRow`** · `src/frontend/features/pi/FactoryRelease.tsx:63-92` · function · ×1 files · ×2 uses

```tsx
export function FactoryReleaseRow({ children }: { children: ReactNode })
```

The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master.
