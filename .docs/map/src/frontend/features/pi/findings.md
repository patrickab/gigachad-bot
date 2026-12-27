# `src/frontend/features/pi/findings`

Draws the findings of an agent session's Findings tab and what a user does with them: fix, dismiss, reopen, clean up.

A finding is a problem recorded in the repository, with evidence and often an explanation. The tab itself, its reading and refreshing sit one directory above in `useThreadFindings.tsx`. It hands the backend's ordered answer to `FindingSections.tsx`, which draws headings where a value changes and never sorts, and that hands each finding to `Finding.tsx`, which reads the details once its row is opened. Selection and actions live in `FindingActions.tsx`, which rows and headings reach through a context: Fix reads fresh details and lets `fixMessage.ts` turn them into one message for the composer, a dismissal waits in the app's undo notice, and any refused action has the panel read again.

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`FindingActions.tsx`](findings/FindingActions.tsx.md)     | What a user does with findings, in the overview and on a finding's page: select, fix, dismiss and reopen them, and… |
| [`FindingPage.tsx`](findings/FindingPage.tsx.md)           | One finding to read and act on, the content beside the findings overview: what is wrong, what to do about it, and the… |
| [`FindingsOverview.tsx`](findings/FindingsOverview.tsx.md) | The findings of the front thread's repository at a glance: how many of which weight, where they lie, and a card for… |
| [`findingLevels.ts`](findings/findingLevels.ts.md)         | How findings rank: by impact when reported, by expected gain when an exploration searched for them. |
| [`fixMessage.ts`](findings/fixMessage.ts.md)               | The message that asks the agent to fix findings of the findings overview, for the user to add how and to send. |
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
| [`findingsView`](findings/snapFindingsView.tsx.md#interface-findingsView) | constant | ×1 | ×1 |  | `src/frontend/features/pi/findings/snapFindingsView.tsx:44-52` |

**`findingsView`** · `src/frontend/features/pi/findings/snapFindingsView.tsx:44-52` · constant · ×1 files · ×1 uses

```tsx
export const findingsView
```
