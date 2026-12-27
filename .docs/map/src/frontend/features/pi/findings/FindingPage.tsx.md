# `src/frontend/features/pi/findings/FindingPage.tsx`

One finding to read and act on, the content beside the findings overview: what is wrong, what to do about it, and the…

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/features/conversation/tools/DiffView.tsx`](../../conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)
- [`src/frontend/features/pi/findings/findingLevels.ts`](findingLevels.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/hooks/useIsMounted.ts`](../../../hooks/useIsMounted.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](snapFindingsView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindingPage`](#interface-FindingPage) | function | ×0 | ×0 | `onDismissed` and `onReopened` hear that the finding was closed or opened, unless the page shows another one by then. | `src/frontend/features/pi/findings/FindingPage.tsx:28-59` |

<a id="interface-FindingPage"></a>

**`FindingPage`** · `src/frontend/features/pi/findings/FindingPage.tsx:28-59` · function · ×0 files · ×0 uses

```tsx
export function FindingPage({ repo, exploration, id, closedReason, isShown, onDismissed, onReopened }: { isShown: boolean; onDismissed: () => void; onReopened: () => void } & OpenedFinding)
```

`onDismissed` and `onReopened` hear that the finding was closed or opened, unless the page shows another one by then.
