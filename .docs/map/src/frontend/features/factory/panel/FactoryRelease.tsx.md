# `src/frontend/features/factory/panel/FactoryRelease.tsx`

Shows that the running factory is behind its master branch, with a button to promote it

The factory runs from a promoted release, not straight from its repository's master. This wraps the overview's row of view switches, which turns warm with a promote button when commits are waiting.

Consumes:
- The shared factory read of the release status and the promote action, always for the factory's own repository rather than the session's
- The caller's word on whether the overview is shown

Provides:
- A wrapper around the row of view switches

Invariants:
- The button promotes only when the status allows it; otherwise its tooltip gives the reason
- A refused promotion, a failed one with its log path, and an unreadable status are shown
- A promotion's outcome shows only if this panel started it or saw it running

State:
- The start time of the watched promotion, in component state; the status is held by the shared factory read

Facts:
- Each status read starts a factory process, and a killed promotion sends no notice, so the status is polled only while a promotion is unfinished
- The status is read on show and after `release` notices, at least 30 s apart; while a promotion is unfinished the read's `isUrgent` skips that rest
- A click on the button starts no status read of its own: the polling it switches on begins with one, and the button stays blocked until that answer
- After a successful promotion open Pi sessions need /reload to use the new release
- The button uses aria-disabled and guards its click handler

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../../components/ui/PillPopover.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](../../../hooks/useFactoryNotices.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryReleaseRow`](#interface-FactoryReleaseRow) | function | ×1 | ×2 | The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master. | `src/frontend/features/factory/panel/FactoryRelease.tsx:67-96` |

<a id="interface-FactoryReleaseRow"></a>

**`FactoryReleaseRow`** · `src/frontend/features/factory/panel/FactoryRelease.tsx:67-96` · function · ×1 files · ×2 uses

```tsx
export function FactoryReleaseRow({ isShown, children }: {
  /** False while mounted but hidden: the release status is then not read. */
  isShown: boolean
  children: ReactNode
})
```

The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master.
