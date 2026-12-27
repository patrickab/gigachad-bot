# `src/frontend/features/pi/useThreadFindings.tsx`

The Findings tab of an agent session: shows its repository's problems and lets the user act on them.

It reads the panel's findings from the backend again and again while they are shown and hands them to the drawing parts in `findings/`. A person selects, fixes, dismisses and reopens findings there and starts the clean-up, a run of the explainer agent over all open findings.

Consumes:
- One backend answer with all sections of the panel, already ordered and grouped
- The session ids of the thread, for the local scope
- The list of checkouts, to find the primary checkout evidence files are relative to
- From the undo context: which findings are being dismissed
- From the caller: a stable function that takes the message asking for a fix

Provides:
- The Findings launcher and pinned panel of a thread tab
- The findings view for a repository and a set of session ids

Invariants:
- Findings of one scope are not shown under the other scope's name
- Every start or end of a dismissal changes the polling's restart key, so the panel is read at once and a refused, half-written dismissal shows what is really open

State:
- Last answer, opened sections and chosen exploration in the view; the scope as a device setting

Facts:
- Polls every 10 seconds only while the tab is active and the panel shown
- Dismissed findings are taken out of the last answer when the write succeeds, else they would show again until the next read
- The local scope falls back to the repository's findings when the session has none, and the view says so

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/findings/Finding.tsx`](findings/Finding.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](findings/FindingActions.tsx.md)
- [`src/frontend/features/pi/findings/FindingSections.tsx`](findings/FindingSections.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](useThreadWork.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../hooks/usePlainKeys.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFindings`](#interface-useThreadFindings) | function | ×1 | ×1 | The Findings panel of thread `threadId`, whose folder is `repo`, closed until its tab is clicked or `i` is pressed,… | `src/frontend/features/pi/useThreadFindings.tsx:142-155` |
| [`FindingsView`](#interface-FindingsView) | function | ×0 | ×0 | The findings of repository `repo`: those seen by the sessions `ownIds`, or all, as the switch says; `onFix` takes the… | `src/frontend/features/pi/useThreadFindings.tsx:50-112` |

<a id="interface-useThreadFindings"></a>

**`useThreadFindings`** · `src/frontend/features/pi/useThreadFindings.tsx:142-155` · function · ×1 files · ×1 uses

```tsx
export function useThreadFindings(threadId: string, repo: string, onFix: (message: string) => void): ReactNode
```

The Findings panel of thread `threadId`, whose folder is `repo`, closed until its tab is clicked or `i` is pressed, which also closes it (`f` belongs to the click hints). Pass a stable `onFix`.

<a id="interface-FindingsView"></a>

**`FindingsView`** · `src/frontend/features/pi/useThreadFindings.tsx:50-112` · function · ×0 files · ×0 uses

```tsx
export function FindingsView({ repo, ownIds, onFix }: { repo: string; ownIds: readonly string[]; onFix: (message: string) => void })
```

The findings of repository `repo`: those seen by the sessions `ownIds`, or all, as the switch says; `onFix` takes the message that asks to fix some.
