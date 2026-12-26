# `src/frontend/features/pi/findings`

Draws the findings of an agent session's Findings tab and what a user does with them: fix, dismiss, reopen, clean up.

A finding is a problem recorded in the repository, with evidence and often an explanation. The tab itself, its reading and refreshing sit one directory above in `useThreadFindings.tsx`. It hands the backend's ordered answer to `FindingSections.tsx`, which draws headings where a value changes and never sorts, and that hands each finding to `Finding.tsx`, which reads the details once its row is opened. Selection and actions live in `FindingActions.tsx`, which rows and headings reach through a context: Fix reads fresh details and lets `fixMessage.ts` turn them into one message for the composer, a dismissal waits in the app's undo notice, and any refused action has the panel read again.

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`Finding.tsx`](findings/Finding.tsx.md)                 | One finding of the Findings panel: its row, its explanation below it, and its details once opened. |
| [`FindingActions.tsx`](findings/FindingActions.tsx.md)   | What a user does with findings of the Findings panel: select, fix, dismiss and reopen them, and start the explainer's… |
| [`FindingSections.tsx`](findings/FindingSections.tsx.md) | The sections of the Findings panel, drawn from one answer of the backend (contract findings-panel). |
| [`fixMessage.ts`](findings/fixMessage.ts.md)             | The message that asks the agent to fix findings of the Findings panel, as Markdown for the user to read and send. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/conversation/tools/`](../conversation/tools.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CategoryOverview`](findings/FindingSections.tsx.md#interface-CategoryOverview) | function | ×1 | ×1 | What became of the reported findings per category, collapsed. | `src/frontend/features/pi/findings/FindingSections.tsx:168-190` |
| [`CleanUpButton`](findings/FindingActions.tsx.md#interface-CleanUpButton) | function | ×1 | ×1 | Starts the explainer's run over all open findings, once `isReady`: whether one runs is known. A refusal takes a line of… | `src/frontend/features/pi/findings/FindingActions.tsx:226-252` |
| [`CollapsedFindings`](findings/FindingSections.tsx.md#interface-CollapsedFindings) | function | ×1 | ×2 | A section behind one line with its number, nothing when it is empty; the medium one is open findings, the other closed… | `src/frontend/features/pi/findings/FindingSections.tsx:74-105` |
| [`ExploredFindings`](findings/FindingSections.tsx.md#interface-ExploredFindings) | function | ×1 | ×1 | The shown exploration's open findings: category, then gain, then complexity. | `src/frontend/features/pi/findings/FindingSections.tsx:108-137` |
| [`FindingActionsContext`](findings/FindingActions.tsx.md#interface-FindingActionsContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/findings/FindingActions.tsx:51` |
| [`FindingsFolderContext`](findings/Finding.tsx.md#interface-FindingsFolderContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/findings/Finding.tsx:30` |
| [`ImportantFindings`](findings/FindingSections.tsx.md#interface-ImportantFindings) | function | ×1 | ×1 | The open critical and high ones. One flat list, so a finding whose neighbours change stays open. | `src/frontend/features/pi/findings/FindingSections.tsx:54-71` |
| [`SelectionControls`](findings/FindingActions.tsx.md#interface-SelectionControls) | function | ×1 | ×1 | Selects every open finding of the panel, with the number selected and what can be done with those. | `src/frontend/features/pi/findings/FindingActions.tsx:210-223` |
| [`findingKey`](findings/FindingActions.tsx.md#interface-findingKey) | constant | ×1 | ×1 | A finding is only unique within its exploration. | `src/frontend/features/pi/findings/FindingActions.tsx:18` |
| [`openFindings`](findings/FindingActions.tsx.md#interface-openFindings) | constant | ×1 | ×2 | The panel's open findings, those of collapsed sections included. | `src/frontend/features/pi/findings/FindingActions.tsx:24` |
| [`useFindingActions`](findings/FindingActions.tsx.md#interface-useFindingActions) | function | ×1 | ×1 | The actions on the findings of repository `repo`, the dialog they ask in and why the last one failed. | `src/frontend/features/pi/findings/FindingActions.tsx:70-138` |
| [`withoutFindings`](findings/FindingActions.tsx.md#interface-withoutFindings) | function | ×1 | ×2 | `panel` without the open findings of `keys`. | `src/frontend/features/pi/findings/FindingActions.tsx:27-32` |

**`CategoryOverview`** · `src/frontend/features/pi/findings/FindingSections.tsx:168-190` · function · ×1 files · ×1 uses

```tsx
export function CategoryOverview({ categories }: { categories: FindingsPanel["categories"] })
```

What became of the reported findings per category, collapsed.

**`CleanUpButton`** · `src/frontend/features/pi/findings/FindingActions.tsx:226-252` · function · ×1 files · ×1 uses

```tsx
export function CleanUpButton({ repo, isReady, isRunning, onAnswered }: {
  repo: string
  isReady: boolean
  isRunning: boolean
  onAnswered: (isStarted: boolean) => void
})
```

Starts the explainer's run over all open findings, once `isReady`: whether one runs is known. A refusal takes a line of its own in the wrapping row.

**`CollapsedFindings`** · `src/frontend/features/pi/findings/FindingSections.tsx:74-105` · function · ×1 files · ×2 uses

```tsx
export function CollapsedFindings({ label, name, section, openSections, onOpenSections }: {
  label: string
  name: PanelSection
  section: FindingSection
  openSections: readonly PanelSection[]
  onOpenSections: (sections: readonly PanelSection[]) => void
})
```

A section behind one line with its number, nothing when it is empty; the medium one is open findings, the other closed ones.

**`ExploredFindings`** · `src/frontend/features/pi/findings/FindingSections.tsx:108-137` · function · ×1 files · ×1 uses

```tsx
export function ExploredFindings({ panel, onChoose }: { panel: FindingsPanel; onChoose: (exploration: string) => void })
```

The shown exploration's open findings: category, then gain, then complexity.

**`FindingActionsContext`** · `src/frontend/features/pi/findings/FindingActions.tsx:51` · constant · ×1 files · ×2 uses

```tsx
export const FindingActionsContext
```

**`FindingsFolderContext`** · `src/frontend/features/pi/findings/Finding.tsx:30` · constant · ×1 files · ×2 uses

```tsx
export const FindingsFolderContext
```

**`ImportantFindings`** · `src/frontend/features/pi/findings/FindingSections.tsx:54-71` · function · ×1 files · ×1 uses

```tsx
export function ImportantFindings({ section }: { section: FindingSection })
```

The open critical and high ones. One flat list, so a finding whose neighbours change stays open.

**`SelectionControls`** · `src/frontend/features/pi/findings/FindingActions.tsx:210-223` · function · ×1 files · ×1 uses

```tsx
export function SelectionControls({ open }: { open: readonly FindingRef[] })
```

Selects every open finding of the panel, with the number selected and what can be done with those.

**`findingKey`** · `src/frontend/features/pi/findings/FindingActions.tsx:18` · constant · ×1 files · ×1 uses

```tsx
export const findingKey
```

A finding is only unique within its exploration.

**`openFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:24` · constant · ×1 files · ×2 uses

```tsx
export const openFindings
```

The panel's open findings, those of collapsed sections included.

**`useFindingActions`** · `src/frontend/features/pi/findings/FindingActions.tsx:70-138` · function · ×1 files · ×1 uses

```tsx
export function useFindingActions({ repo, onFix, onDismissed, readAgain }: {
  repo: string
  /** Takes the message that asks for the fix. */
  onFix: (message: string) => void
  /** The findings of `keys` are closed: the panel read before still lists them. */
  onDismissed: (keys: ReadonlySet<string>) => void
  readAgain: () => void
})
```

The actions on the findings of repository `repo`, the dialog they ask in and why the last one failed.

**`withoutFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:27-32` · function · ×1 files · ×2 uses

```tsx
export function withoutFindings(panel: FindingsPanel, keys: ReadonlySet<string>): FindingsPanel
```

`panel` without the open findings of `keys`.
