# `src/frontend/features/pi/PrunedContext.tsx`

Shows tool calls pruned from the model's context, and holds the fold-out row of pruned, folded and injected context

Pruning replaces old tool calls by a summary in what the model sees, while the thread keeps them whole. The transcript follows the model's view: covered calls are hidden and one summary row stands where the prune ran; opening it shows the summary and its calls in place, boxed as pruned.

Consumes:
- contextPruned thread items of any harness: the covered call ids, the summary text and, when reported, the freed tokens
- The summary as plain text: the harness adapter strips any wrapper

Provides:
- For each tool call, whether it was pruned, by which summary, and whether that summary is open
- The before and after token label and a tool call's size, also used for folded context
- The dashed one-line row that folds its content out, shared by pruned, folded and injected context; without content it is a plain line
- Holding an element at its place on screen while content above it opens or closes

Invariants:
- An answer subscribes to a string of only its own calls' states, so a prune or toggle elsewhere does not re-render it
- A context_prune call belongs to the summary it wrote, even when a later prune covers it
- The transcript must set the store's index and its reveal action; until then no call is hidden and jumps do nothing

State:
- Open summaries and the index live in one store per transcript, in memory only

Facts:
- The count after a prune is an estimate even with reported freed tokens: 4 characters per token of the summary and the calls' stubs; freed tokens that are not reported are estimated at the same rate from the calls' arguments and results
- Clicking a row's toggle holds it in place; holding lasts 600 ms and ends at the reader's first wheel, touch or key

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](InjectedContext.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextRow`](#interface-ContextRow) | function | ×2 | ×4 | The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content. | `src/frontend/features/pi/PrunedContext.tsx:216-242` |
| [`PrunedBox`](#interface-PrunedBox) | function | ×1 | ×4 |  | `src/frontend/features/pi/PrunedContext.tsx:275-282` |
| [`PrunedProvider`](#interface-PrunedProvider) | function | ×1 | ×2 |  | `src/frontend/features/pi/PrunedContext.tsx:150-152` |
| [`PrunedState`](#interface-PrunedState) | interface | ×1 | ×3 | A pruned call as an answer shows it: hidden while its summary is closed, boxed while open. | `src/frontend/features/pi/PrunedContext.tsx:104-107` |
| [`PrunedStore`](#interface-PrunedStore) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:109-118` |
| [`PrunedSummaryRow`](#interface-PrunedSummaryRow) | function | ×1 | ×1 | The row where a prune ran: open, it shows the summary with a jump to its calls. | `src/frontend/features/pi/PrunedContext.tsx:245-273` |
| [`contextTokensLabel`](#interface-contextTokensLabel) | function | ×1 | ×1 | The estimated context before and after, as `~12k → 800 tok`; "" when nothing is known. | `src/frontend/features/pi/PrunedContext.tsx:46-51` |
| [`createPrunedStore`](#interface-createPrunedStore) | function | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:120-146` |
| [`holdInPlace`](#interface-holdInPlace) | function | ×1 | ×1 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/pi/PrunedContext.tsx:186-204` |
| [`prunedIndex`](#interface-prunedIndex) | function | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:58-101` |
| [`toolCallChars`](#interface-toolCallChars) | function | ×1 | ×1 | Characters a tool call sent the model: its arguments and its result. | `src/frontend/features/pi/PrunedContext.tsx:54-56` |
| [`usePrunedStates`](#interface-usePrunedStates) | function | ×1 | ×1 | The state of the pruned ones among `callIds`, by call id. Re-renders only when one of these calls changes. | `src/frontend/features/pi/PrunedContext.tsx:157-178` |
| [`PrunedIndex`](#interface-PrunedIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:36-41` |
| [`PrunedItem`](#interface-PrunedItem) | type | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:13` |
| [`PrunedSummaryInfo`](#interface-PrunedSummaryInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:22-34` |

<a id="interface-ContextRow"></a>

**`ContextRow`** · `src/frontend/features/pi/PrunedContext.tsx:216-242` · function · ×2 files · ×4 uses

```tsx
export function ContextRow({ icon: Icon, label, open, onToggle, children }: ContextRowProps)
```

The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content.

<a id="interface-PrunedBox"></a>

**`PrunedBox`** · `src/frontend/features/pi/PrunedContext.tsx:275-282` · function · ×1 files · ×4 uses

```tsx
export function PrunedBox({ callIds, children }: { callIds: string[]; children: ReactNode })
```

<a id="interface-PrunedProvider"></a>

**`PrunedProvider`** · `src/frontend/features/pi/PrunedContext.tsx:150-152` · function · ×1 files · ×2 uses

```tsx
export function PrunedProvider({ store, children }: { store: PrunedStore; children: ReactNode })
```

<a id="interface-PrunedState"></a>

**`PrunedState`** · `src/frontend/features/pi/PrunedContext.tsx:104-107` · interface · ×1 files · ×3 uses

```tsx
export interface PrunedState
```

A pruned call as an answer shows it: hidden while its summary is closed, boxed while open.

<a id="interface-PrunedStore"></a>

**`PrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:109-118` · interface · ×1 files · ×1 uses

```tsx
export interface PrunedStore
```

<a id="interface-PrunedSummaryRow"></a>

**`PrunedSummaryRow`** · `src/frontend/features/pi/PrunedContext.tsx:245-273` · function · ×1 files · ×1 uses

```tsx
export function PrunedSummaryRow({ item }: { item: PrunedItem })
```

The row where a prune ran: open, it shows the summary with a jump to its calls.

<a id="interface-contextTokensLabel"></a>

**`contextTokensLabel`** · `src/frontend/features/pi/PrunedContext.tsx:46-51` · function · ×1 files · ×1 uses

```tsx
export function contextTokensLabel(freedTokens: number | null, freedChars: number, keptChars: number): string
```

The estimated context before and after, as `~12k → 800 tok`; "" when nothing is known.

<a id="interface-createPrunedStore"></a>

**`createPrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:120-146` · function · ×1 files · ×1 uses

```tsx
export function createPrunedStore(): PrunedStore
```

<a id="interface-holdInPlace"></a>

**`holdInPlace`** · `src/frontend/features/pi/PrunedContext.tsx:186-204` · function · ×1 files · ×1 uses

```tsx
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.

<a id="interface-prunedIndex"></a>

**`prunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:58-101` · function · ×1 files · ×1 uses

```tsx
export function prunedIndex(turns: readonly { items: readonly ThreadItem[] }[]): PrunedIndex
```

<a id="interface-toolCallChars"></a>

**`toolCallChars`** · `src/frontend/features/pi/PrunedContext.tsx:54-56` · function · ×1 files · ×1 uses

```tsx
export function toolCallChars(item: Extract<ThreadItem, { kind: "toolCall" }>): number
```

Characters a tool call sent the model: its arguments and its result.

<a id="interface-usePrunedStates"></a>

**`usePrunedStates`** · `src/frontend/features/pi/PrunedContext.tsx:157-178` · function · ×1 files · ×1 uses

```tsx
export function usePrunedStates(callIds: readonly string[]): ReadonlyMap<string, PrunedState>
```

The state of the pruned ones among `callIds`, by call id. Re-renders only when one of these calls changes.

<a id="interface-PrunedIndex"></a>

**`PrunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:36-41` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedIndex
```

<a id="interface-PrunedItem"></a>

**`PrunedItem`** · `src/frontend/features/pi/PrunedContext.tsx:13` · type · ×0 files · ×0 uses

```tsx
export type PrunedItem
```

<a id="interface-PrunedSummaryInfo"></a>

**`PrunedSummaryInfo`** · `src/frontend/features/pi/PrunedContext.tsx:22-34` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedSummaryInfo
```
