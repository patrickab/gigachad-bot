# `src/frontend/features/pi/findings/FindingsOverview.tsx`

The sidebar overview of a repository's findings: counts by weight, a map by category and a card for each.

Findings are problems agents reported while working or found in an exploration of the repository. Local shows what the front thread's sessions saw, Global the repository's.

Consumes:
- The backend's findings panel, the front thread and its session ids, and the shared finding actions

Provides:
- Browsing reported and explored findings by weight and category, filtering by weight, quick wins or category, and opening one
- Fixing, dismissing and selecting findings, and starting a clean-up
- The track record of reported findings per category

State:
- The scope as a device setting; source, filters, chosen exploration and the open closed section only while mounted

Facts:
- The panel is read every 10 s while shown, and at once when a pending dismissal settles
- A read belongs to its scope and session ids, so another scope's findings are not shown under this one
- A session without findings shows the repository's, with a note
- A finding whose dismissal is pending is hidden
- Findings closed by the explainer are requested only while their section is open
- A weight or category filter with nothing left under it no longer counts

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)
- [`src/frontend/features/pi/findings/findingLevels.ts`](findingLevels.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/projectThread.ts`](../projectThread.ts.md)
- [`src/frontend/features/threads/useThreadWork.ts`](../../threads/useThreadWork.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](snapFindingsView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindingsOverview`](#interface-FindingsOverview) | function | ×0 | ×0 |  | `src/frontend/features/pi/findings/FindingsOverview.tsx:41-52` |

<a id="interface-FindingsOverview"></a>

**`FindingsOverview`** · `src/frontend/features/pi/findings/FindingsOverview.tsx:41-52` · function · ×0 files · ×0 uses

```tsx
export function FindingsOverview({ repo = null, ...props }: OverviewProps)
```
