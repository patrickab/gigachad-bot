# `src/frontend/features/factory/panel/FactoryRelease.tsx`

Shows that the running factory is behind its master branch, with a button to promote it

The factory runs from a promoted release, not straight from its repository's master. This wraps a row of the factory overview, which turns warm with a promote button when commits are waiting.

Consumes:
- The factory's release status and its promote action, both asked without a repository, so the factory picks it and not the session
- The caller's word on whether the overview is shown

Provides:
- A row around the caller's controls; the text beside the button gives the number of commits waiting or why promoting is not possible
- A popover listing the commits not promoted

Invariants:
- The button promotes only when the status allows it
- A promotion's outcome shows only if this panel started it or saw it running

State:
- The start time of the watched promotion, in component state

Facts:
- A killed promotion sends no notice, so the status is also polled while a promotion is unfinished
- After a click the button stays blocked until a status read that knows of the started promotion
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
| [`FactoryReleaseRow`](#interface-FactoryReleaseRow) | function | ×1 | ×2 | `children` as a row, tinted and with a promote button while the factory is behind its master. Without either it takes… | `src/frontend/features/factory/panel/FactoryRelease.tsx:54-83` |

<a id="interface-FactoryReleaseRow"></a>

**`FactoryReleaseRow`** · `src/frontend/features/factory/panel/FactoryRelease.tsx:54-83` · function · ×1 files · ×2 uses

```tsx
export function FactoryReleaseRow({ isShown, children }: {
  /** False while mounted but hidden: the release status is then not read. */
  isShown: boolean
  children?: ReactNode
})
```

`children` as a row, tinted and with a promote button while the factory is behind its master. Without either it takes no space.
