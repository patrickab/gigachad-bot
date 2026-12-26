# `src/frontend/features/pi/PrunedContext.tsx`

Shows which tool calls were pruned from the model's context and lets the user bring them back into view.

Pruning replaces old tool calls by a summary in what the model sees, while the thread keeps them whole. The transcript follows the model's view: covered calls are hidden and one summary row stands where the prune ran; opening it shows the summary and its calls in place, boxed as pruned.

Consumes:
- contextPruned thread items of any harness: the covered call ids, the summary text and, when reported, the freed tokens
- The summary format of Pi's pi-context-prune extension (tag, range header, refs footer), which is stripped for display

Provides:
- For each tool call, whether it was pruned, by which summary, and whether that summary is open
- The before and after token label, also used for folded context
- Holding an element at its place on screen while content above it opens or closes

Invariants:
- An answer subscribes to a string of only its own calls' states, so a prune or toggle elsewhere does not re-render it
- A context_prune call belongs to the summary it wrote, even when a later prune covers it
- The transcript must set the store's index and its reveal action; until then nothing is pruned and jumps do nothing

State:
- Open summaries and the index live in one store per transcript, in memory only

Facts:
- The count after a prune is an estimate even with reported freed tokens: 4 characters per token of the summary and the calls' stubs; freed tokens that are not reported are estimated at the same rate from the calls' arguments and results
- Holding in place lasts 600 ms and ends at the reader's first wheel, touch or key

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
| [`holdInPlace`](#interface-holdInPlace) | function | ×3 | ×3 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/pi/PrunedContext.tsx:211-229` |
| [`PrunedBox`](#interface-PrunedBox) | function | ×1 | ×4 | Pruned calls brought back while their summary is open: one dashed box per run. | `src/frontend/features/pi/PrunedContext.tsx:280-287` |
| [`PrunedProvider`](#interface-PrunedProvider) | function | ×1 | ×2 |  | `src/frontend/features/pi/PrunedContext.tsx:174-176` |
| [`PrunedState`](#interface-PrunedState) | interface | ×1 | ×3 | A pruned call as an answer shows it: hidden while its summary is closed, boxed while open. | `src/frontend/features/pi/PrunedContext.tsx:129-131` |
| [`PrunedStore`](#interface-PrunedStore) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:133-142` |
| [`PrunedSummaryRow`](#interface-PrunedSummaryRow) | function | ×1 | ×1 | The row where a prune ran: one line while closed; open, its text and a jump to its calls, which reappear in place. | `src/frontend/features/pi/PrunedContext.tsx:232-277` |
| [`contextTokensLabel`](#interface-contextTokensLabel) | function | ×1 | ×1 | `~12k → 800 tok`: the context before and after, both estimated. After is `keptChars` at 4 characters per token; before… | `src/frontend/features/pi/PrunedContext.tsx:69-74` |
| [`createPrunedStore`](#interface-createPrunedStore) | function | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:144-170` |
| [`prunedIndex`](#interface-prunedIndex) | function | ×1 | ×1 | Every pruned call and every summary of the transcript's `turns`, with the answers (turns) its calls sit in. | `src/frontend/features/pi/PrunedContext.tsx:82-126` |
| [`toolCallChars`](#interface-toolCallChars) | function | ×1 | ×1 | Characters a tool call sent the model: its arguments and its result. | `src/frontend/features/pi/PrunedContext.tsx:77-79` |
| [`usePrunedStates`](#interface-usePrunedStates) | function | ×1 | ×1 | The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only… | `src/frontend/features/pi/PrunedContext.tsx:182-203` |
| [`PrunedCall`](#interface-PrunedCall) | interface | ×0 | ×0 | A pruned call: the item id of the summary that replaced it. | `src/frontend/features/pi/PrunedContext.tsx:30-32` |
| [`PrunedIndex`](#interface-PrunedIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:50-53` |
| [`PrunedItem`](#interface-PrunedItem) | type | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:19` |
| [`PrunedSummaryInfo`](#interface-PrunedSummaryInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:34-48` |
| [`cleanSummary`](#interface-cleanSummary) | function | ×0 | ×0 | The summary's own text: pi-context-prune wraps it in a tag, heads it with its range and older ones end in a refs footer. | `src/frontend/features/pi/PrunedContext.tsx:61-63` |

<a id="interface-holdInPlace"></a>

**`holdInPlace`** · `src/frontend/features/pi/PrunedContext.tsx:211-229` · function · ×3 files · ×3 uses

```tsx
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.

<a id="interface-PrunedBox"></a>

**`PrunedBox`** · `src/frontend/features/pi/PrunedContext.tsx:280-287` · function · ×1 files · ×4 uses

```tsx
export function PrunedBox({ callIds, children }: { callIds: string[]; children: ReactNode })
```

Pruned calls brought back while their summary is open: one dashed box per run.

<a id="interface-PrunedProvider"></a>

**`PrunedProvider`** · `src/frontend/features/pi/PrunedContext.tsx:174-176` · function · ×1 files · ×2 uses

```tsx
export function PrunedProvider({ store, children }: { store: PrunedStore; children: ReactNode })
```

<a id="interface-PrunedState"></a>

**`PrunedState`** · `src/frontend/features/pi/PrunedContext.tsx:129-131` · interface · ×1 files · ×3 uses

```tsx
export interface PrunedState extends PrunedCall
```

A pruned call as an answer shows it: hidden while its summary is closed, boxed while open.

<a id="interface-PrunedStore"></a>

**`PrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:133-142` · interface · ×1 files · ×1 uses

```tsx
export interface PrunedStore
```

<a id="interface-PrunedSummaryRow"></a>

**`PrunedSummaryRow`** · `src/frontend/features/pi/PrunedContext.tsx:232-277` · function · ×1 files · ×1 uses

```tsx
export function PrunedSummaryRow({ item }: { item: PrunedItem })
```

The row where a prune ran: one line while closed; open, its text and a jump to its calls, which reappear in place.

<a id="interface-contextTokensLabel"></a>

**`contextTokensLabel`** · `src/frontend/features/pi/PrunedContext.tsx:69-74` · function · ×1 files · ×1 uses

```tsx
export function contextTokensLabel(freedTokens: number | null, freedChars: number, keptChars: number): string
```

`~12k → 800 tok`: the context before and after, both estimated. After is `keptChars` at 4 characters per token; before adds
the freed tokens as reported, else `freedChars` at that rate. "" when nothing is known.

<a id="interface-createPrunedStore"></a>

**`createPrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:144-170` · function · ×1 files · ×1 uses

```tsx
export function createPrunedStore(): PrunedStore
```

<a id="interface-prunedIndex"></a>

**`prunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:82-126` · function · ×1 files · ×1 uses

```tsx
export function prunedIndex(turns: readonly { items: readonly ThreadItem[] }[]): PrunedIndex
```

Every pruned call and every summary of the transcript's `turns`, with the answers (turns) its calls sit in.

<a id="interface-toolCallChars"></a>

**`toolCallChars`** · `src/frontend/features/pi/PrunedContext.tsx:77-79` · function · ×1 files · ×1 uses

```tsx
export function toolCallChars(item: Extract<ThreadItem, { kind: "toolCall" }>): number
```

Characters a tool call sent the model: its arguments and its result.

<a id="interface-usePrunedStates"></a>

**`usePrunedStates`** · `src/frontend/features/pi/PrunedContext.tsx:182-203` · function · ×1 files · ×1 uses

```tsx
export function usePrunedStates(callIds: readonly string[]): ReadonlyMap<string, PrunedState>
```

The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only these
calls' states, so a prune or a toggle elsewhere leaves this answer's render alone.

<a id="interface-PrunedCall"></a>

**`PrunedCall`** · `src/frontend/features/pi/PrunedContext.tsx:30-32` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedCall
```

A pruned call: the item id of the summary that replaced it.

<a id="interface-PrunedIndex"></a>

**`PrunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:50-53` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedIndex
```

<a id="interface-PrunedItem"></a>

**`PrunedItem`** · `src/frontend/features/pi/PrunedContext.tsx:19` · type · ×0 files · ×0 uses

```tsx
export type PrunedItem
```

<a id="interface-PrunedSummaryInfo"></a>

**`PrunedSummaryInfo`** · `src/frontend/features/pi/PrunedContext.tsx:34-48` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedSummaryInfo
```

<a id="interface-cleanSummary"></a>

**`cleanSummary`** · `src/frontend/features/pi/PrunedContext.tsx:61-63` · function · ×0 files · ×0 uses

```tsx
export function cleanSummary(text: string): string
```

The summary's own text: pi-context-prune wraps it in a tag, heads it with its range and older ones end in a refs footer.
