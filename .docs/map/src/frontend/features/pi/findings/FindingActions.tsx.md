# `src/frontend/features/pi/findings/FindingActions.tsx`

What a user does with findings, in the overview and on a finding's page: select, fix, dismiss, reopen and clean up. A…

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

- [`src/frontend/features/pi/findings/FindingPage.tsx`](FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](FindingsOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindingActionsContext`](#interface-FindingActionsContext) | constant | ×2 | ×4 |  | `src/frontend/features/pi/findings/FindingActions.tsx:46` |
| [`useFindingActions`](#interface-useFindingActions) | function | ×2 | ×2 |  | `src/frontend/features/pi/findings/FindingActions.tsx:63-132` |
| [`CleanUpButton`](#interface-CleanUpButton) | function | ×1 | ×1 | Starts the explainer's run over all open findings; `isReady` says it is known whether one runs. | `src/frontend/features/pi/findings/FindingActions.tsx:211-237` |
| [`OpenFindingButtons`](#interface-OpenFindingButtons) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/FindingActions.tsx:162-169` |
| [`ReopenButton`](#interface-ReopenButton) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/FindingActions.tsx:171-174` |
| [`SelectFindings`](#interface-SelectFindings) | function | ×1 | ×2 |  | `src/frontend/features/pi/findings/FindingActions.tsx:176-193` |
| [`SelectionControls`](#interface-SelectionControls) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/FindingActions.tsx:195-208` |
| [`findingKey`](#interface-findingKey) | constant | ×1 | ×4 | A finding is only unique within its exploration. | `src/frontend/features/pi/findings/FindingActions.tsx:15` |
| [`openFindings`](#interface-openFindings) | constant | ×1 | ×1 | Those of collapsed sections included, which have refs alone. | `src/frontend/features/pi/findings/FindingActions.tsx:21` |
| [`useFindingActionsContext`](#interface-useFindingActionsContext) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/FindingActions.tsx:48-52` |
| [`withoutFindings`](#interface-withoutFindings) | function | ×1 | ×2 | `panel` without the open findings of `keys`. | `src/frontend/features/pi/findings/FindingActions.tsx:24-29` |

<a id="interface-FindingActionsContext"></a>

**`FindingActionsContext`** · `src/frontend/features/pi/findings/FindingActions.tsx:46` · constant · ×2 files · ×4 uses

```tsx
export const FindingActionsContext
```

<a id="interface-useFindingActions"></a>

**`useFindingActions`** · `src/frontend/features/pi/findings/FindingActions.tsx:63-132` · function · ×2 files · ×2 uses

```tsx
export function useFindingActions({ repo, onFix, onDismissed, onReopened, readAgain }: {
  repo: string
  /** Takes the message that asks for the fix; null while no thread can. */
  onFix: ((message: string) => void) | null
  /** The findings of `keys` are closed: the panel read before still lists them. */
  onDismissed: (keys: ReadonlySet<string>) => void
  onReopened?: () => void
  readAgain: () => void
})
```

<a id="interface-CleanUpButton"></a>

**`CleanUpButton`** · `src/frontend/features/pi/findings/FindingActions.tsx:211-237` · function · ×1 files · ×1 uses

```tsx
export function CleanUpButton({ repo, isReady, isRunning, onAnswered }: {
  repo: string
  isReady: boolean
  isRunning: boolean
  onAnswered: (isStarted: boolean) => void
})
```

Starts the explainer's run over all open findings; `isReady` says it is known whether one runs.

<a id="interface-OpenFindingButtons"></a>

**`OpenFindingButtons`** · `src/frontend/features/pi/findings/FindingActions.tsx:162-169` · function · ×1 files · ×1 uses

```tsx
export function OpenFindingButtons({ finding }: { finding: FindingRef })
```

<a id="interface-ReopenButton"></a>

**`ReopenButton`** · `src/frontend/features/pi/findings/FindingActions.tsx:171-174` · function · ×1 files · ×1 uses

```tsx
export function ReopenButton({ finding }: { finding: FindingRef })
```

<a id="interface-SelectFindings"></a>

**`SelectFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:176-193` · function · ×1 files · ×2 uses

```tsx
export function SelectFindings({ findings, label, className }: { findings: readonly FindingRef[]; label: string; className?: string })
```

<a id="interface-SelectionControls"></a>

**`SelectionControls`** · `src/frontend/features/pi/findings/FindingActions.tsx:195-208` · function · ×1 files · ×1 uses

```tsx
export function SelectionControls({ open }: { open: readonly FindingRef[] })
```

<a id="interface-findingKey"></a>

**`findingKey`** · `src/frontend/features/pi/findings/FindingActions.tsx:15` · constant · ×1 files · ×4 uses

```tsx
export const findingKey
```

A finding is only unique within its exploration.

<a id="interface-openFindings"></a>

**`openFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:21` · constant · ×1 files · ×1 uses

```tsx
export const openFindings
```

Those of collapsed sections included, which have refs alone.

<a id="interface-useFindingActionsContext"></a>

**`useFindingActionsContext`** · `src/frontend/features/pi/findings/FindingActions.tsx:48-52` · function · ×1 files · ×1 uses

```tsx
export function useFindingActionsContext(): FindingActions
```

<a id="interface-withoutFindings"></a>

**`withoutFindings`** · `src/frontend/features/pi/findings/FindingActions.tsx:24-29` · function · ×1 files · ×2 uses

```tsx
export function withoutFindings(panel: FindingsPanel, keys: ReadonlySet<string>): FindingsPanel
```

`panel` without the open findings of `keys`.
