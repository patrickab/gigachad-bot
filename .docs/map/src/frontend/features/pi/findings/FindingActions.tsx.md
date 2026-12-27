# `src/frontend/features/pi/findings/FindingActions.tsx`

What a user does with findings of the Findings panel: select, fix, dismiss and reopen them, and start the explainer's…

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/pi/findings/fixMessage.ts`](fixMessage.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/Finding.tsx`](Finding.tsx.md)
- [`src/frontend/features/pi/findings/FindingSections.tsx`](FindingSections.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../useThreadFindings.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findingKey`](#interface-findingKey) | constant | ×3 | ×3 | A finding is only unique within its exploration. | `src/frontend/features/pi/findings/FindingActions.tsx:18` |
| [`SelectFindings`](#interface-SelectFindings) | function | ×2 | ×3 | Selects all of `findings` at once, half checked while only some are. | `src/frontend/features/pi/findings/FindingActions.tsx:190-207` |
| [`CleanUpButton`](#interface-CleanUpButton) | function | ×1 | ×1 | Starts the explainer's run over all open findings, once `isReady`: whether one runs is known. A refusal takes a line of… | `src/frontend/features/pi/findings/FindingActions.tsx:226-252` |
| [`FindingActionsContext`](#interface-FindingActionsContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/findings/FindingActions.tsx:51` |
| [`OpenFindingButtons`](#interface-OpenFindingButtons) | function | ×1 | ×1 | Fix and Dismiss of one open finding. | `src/frontend/features/pi/findings/FindingActions.tsx:169-176` |
| [`ReopenButton`](#interface-ReopenButton) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/FindingActions.tsx:178-181` |
| [`SelectionControls`](#interface-SelectionControls) | function | ×1 | ×1 | Selects every open finding of the panel, with the number selected and what can be done with those. | `src/frontend/features/pi/findings/FindingActions.tsx:210-223` |
| [`openFindings`](#interface-openFindings) | constant | ×1 | ×2 | The panel's open findings, those of collapsed sections included. | `src/frontend/features/pi/findings/FindingActions.tsx:24` |
| [`useFindingActions`](#interface-useFindingActions) | function | ×1 | ×1 | The actions on the findings of repository `repo`, the dialog they ask in and why the last one failed. | `src/frontend/features/pi/findings/FindingActions.tsx:70-138` |
| [`useUnfolded`](#interface-useUnfolded) | function | ×1 | ×1 | Whether `finding` starts unfolded, and what records a change. | `src/frontend/features/pi/findings/FindingActions.tsx:184-187` |
| [`withoutFindings`](#interface-withoutFindings) | function | ×1 | ×2 | `panel` without the open findings of `keys`. | `src/frontend/features/pi/findings/FindingActions.tsx:27-32` |

<a id="interface-findingKey"></a>

**`findingKey`** · `src/frontend/features/pi/findings/FindingActions.tsx:18` · constant · ×3 files · ×3 uses

```tsx
export const findingKey
```

A finding is only unique within its exploration.

<a id="interface-SelectFindings"></a>

**`SelectFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:190-207` · function · ×2 files · ×3 uses

```tsx
export function SelectFindings({ findings, label, className }: { findings: readonly FindingRef[]; label: string; className?: string })
```

Selects all of `findings` at once, half checked while only some are.

<a id="interface-CleanUpButton"></a>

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

<a id="interface-FindingActionsContext"></a>

**`FindingActionsContext`** · `src/frontend/features/pi/findings/FindingActions.tsx:51` · constant · ×1 files · ×2 uses

```tsx
export const FindingActionsContext
```

<a id="interface-OpenFindingButtons"></a>

**`OpenFindingButtons`** · `src/frontend/features/pi/findings/FindingActions.tsx:169-176` · function · ×1 files · ×1 uses

```tsx
export function OpenFindingButtons({ finding }: { finding: FindingRef })
```

Fix and Dismiss of one open finding.

<a id="interface-ReopenButton"></a>

**`ReopenButton`** · `src/frontend/features/pi/findings/FindingActions.tsx:178-181` · function · ×1 files · ×1 uses

```tsx
export function ReopenButton({ finding }: { finding: FindingRef })
```

<a id="interface-SelectionControls"></a>

**`SelectionControls`** · `src/frontend/features/pi/findings/FindingActions.tsx:210-223` · function · ×1 files · ×1 uses

```tsx
export function SelectionControls({ open }: { open: readonly FindingRef[] })
```

Selects every open finding of the panel, with the number selected and what can be done with those.

<a id="interface-openFindings"></a>

**`openFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:24` · constant · ×1 files · ×2 uses

```tsx
export const openFindings
```

The panel's open findings, those of collapsed sections included.

<a id="interface-useFindingActions"></a>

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

<a id="interface-useUnfolded"></a>

**`useUnfolded`** · `src/frontend/features/pi/findings/FindingActions.tsx:184-187` · function · ×1 files · ×1 uses

```tsx
export function useUnfolded(finding: FindingRef)
```

Whether `finding` starts unfolded, and what records a change.

<a id="interface-withoutFindings"></a>

**`withoutFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:27-32` · function · ×1 files · ×2 uses

```tsx
export function withoutFindings(panel: FindingsPanel, keys: ReadonlySet<string>): FindingsPanel
```

`panel` without the open findings of `keys`.
