# `src/frontend/features/pi/findings`

The overview and pages of a repository's findings, and what a user does with them: fix, dismiss, reopen, clean up.

A finding is a problem recorded in the repository, with evidence and often an explanation. These views belong to the repository of the agent thread in front: `snapFindingsView.tsx` puts an overview into the left sidebar and opens each finding as a page beside the tab.

`FindingsOverview.tsx` shows how many findings of which weight there are and where they lie, and a card for each; `FindingPage.tsx` shows one finding with what to do about it and the proof. Both read the backend again on a repeating poll and share their actions through `FindingActions.tsx`: Fix lets `fixMessage.ts` write a message that names the findings only by number and puts it into the thread's composer, and a dismissal waits in the app's undo notice before it is written, with the finding hidden meanwhile. The evidence on a page opens in the thread's file panel.

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`FindingActions.tsx`](findings/FindingActions.tsx.md)     | What a user does with findings, in the overview and on a finding's page: select, fix, dismiss, reopen and clean up. A… |
| [`FindingPage.tsx`](findings/FindingPage.tsx.md)           | One finding to read and act on: what is wrong, what to do about it, and the proof. Evidence opens in the front thread's… |
| [`FindingsOverview.tsx`](findings/FindingsOverview.tsx.md) | The findings of the front thread's repository at a glance: how many of which weight, where they lie, and a card for… |
| [`findingLevels.ts`](findings/findingLevels.ts.md)         | How findings rank: by impact when reported, by expected gain when an exploration searched for them. |
| [`fixMessage.ts`](findings/fixMessage.ts.md)               | The message that asks the agent to fix findings, for the user to add how and to send. It names only their numbers: the… |
| [`snapFindingsView.tsx`](findings/snapFindingsView.tsx.md) | The findings of the front thread's repository as an overview in the left sidebar, and each finding as content beside… |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/conversation/tools/`](../conversation/tools.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findingsView`](findings/snapFindingsView.tsx.md#interface-findingsView) | constant | ×1 | ×1 |  | `src/frontend/features/pi/findings/snapFindingsView.tsx:43-51` |

**`findingsView`** · `src/frontend/features/pi/findings/snapFindingsView.tsx:43-51` · constant · ×1 files · ×1 uses

```tsx
export const findingsView
```
