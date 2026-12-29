# `src/frontend/features/pi/findings/FindingPage.tsx`

The page of one finding: the problem, proposed solutions and evidence, with fix, dismiss and reopen.

Consumes:
- The finding's details from the backend, the front thread and the shared finding actions

Provides:
- The finding's page, telling its owner when it was dismissed or reopened

Facts:
- The details are read again every 30 s while shown
- Fix works only when the front thread is in the finding's repository
- Evidence files open in the front thread's file panel
- Whether and why a finding is closed comes from the caller, as the details do not tell
- With an explanation, the recommended solution comes first and the original report folds under "As reported"
- Dismiss and reopen callbacks are not called once the page is gone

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
| [`FindingPage`](#interface-FindingPage) | function | ×0 | ×0 | `onDismissed` and `onReopened` are not called once the page is gone. | `src/frontend/features/pi/findings/FindingPage.tsx:27-58` |

<a id="interface-FindingPage"></a>

**`FindingPage`** · `src/frontend/features/pi/findings/FindingPage.tsx:27-58` · function · ×0 files · ×0 uses

```tsx
export function FindingPage({ repo, exploration, id, closedReason, isShown, onDismissed, onReopened }: { isShown: boolean; onDismissed: () => void; onReopened: () => void } & OpenedFinding)
```

`onDismissed` and `onReopened` are not called once the page is gone.
