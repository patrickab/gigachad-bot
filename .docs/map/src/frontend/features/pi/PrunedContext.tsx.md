# `src/frontend/features/pi/PrunedContext.tsx`

Pruned context: the tool calls pi-context-prune took out of what the model sees (`~/git/pi-context-prune`, from…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PRUNE_SUMMARY_TYPE`](#interface-PRUNE_SUMMARY_TYPE) | constant | ×1 | ×2 |  | `src/frontend/features/pi/PrunedContext.tsx:25` |
| [`PrunedBox`](#interface-PrunedBox) | function | ×1 | ×2 | Pruned calls brought back while their summary is open: one dashed box per run. | `src/frontend/features/pi/PrunedContext.tsx:325-332` |
| [`PrunedProvider`](#interface-PrunedProvider) | function | ×1 | ×2 |  | `src/frontend/features/pi/PrunedContext.tsx:216-218` |
| [`PrunedState`](#interface-PrunedState) | interface | ×1 | ×3 | A pruned call as an answer shows it: hidden while its summary is closed, boxed while open. | `src/frontend/features/pi/PrunedContext.tsx:155-157` |
| [`PrunedStore`](#interface-PrunedStore) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:159-171` |
| [`Turn`](#interface-Turn) | interface | ×1 | ×1 | One prompt and everything up to the next: `messages[start, end)`, `start` the prompt (or a compaction). | `src/frontend/features/pi/PrunedContext.tsx:20-23` |
| [`createPrunedStore`](#interface-createPrunedStore) | function | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:173-206` |
| [`holdInPlace`](#interface-holdInPlace) | function | ×1 | ×1 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/pi/PrunedContext.tsx:254-272` |
| [`prunedIndex`](#interface-prunedIndex) | function | ×1 | ×1 | Every pruned call and every summary of `messages`, with the answers (`turns`) its calls sit in. | `src/frontend/features/pi/PrunedContext.tsx:96-152` |
| [`useCharsPerToken`](#interface-useCharsPerToken) | function | ×1 | ×1 | The session model's characters per token, for token estimates outside the pruned rows (e.g. folds). | `src/frontend/features/pi/PrunedContext.tsx:211-214` |
| [`usePrunedStates`](#interface-usePrunedStates) | function | ×1 | ×1 | The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only… | `src/frontend/features/pi/PrunedContext.tsx:224-246` |
| [`PrunedCall`](#interface-PrunedCall) | interface | ×0 | ×0 | A pruned call: the summary that replaced it (its key) and its short ref (`t142`), empty for older summaries. | `src/frontend/features/pi/PrunedContext.tsx:33-36` |
| [`PrunedIndex`](#interface-PrunedIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:51-54` |
| [`PrunedSummaryInfo`](#interface-PrunedSummaryInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:38-49` |
| [`cleanSummary`](#interface-cleanSummary) | function | ×0 | ×0 | The summary's own text: the extension wraps it in a tag, heads it with its range and older ones end in a refs footer. | `src/frontend/features/pi/PrunedContext.tsx:86-88` |
| [`isPruneSummary`](#interface-isPruneSummary) | function | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:62-64` |
| [`summaryKey`](#interface-summaryKey) | function | ×0 | ×0 | A summary's key: its first call's id, unique as a call is pruned once. | `src/frontend/features/pi/PrunedContext.tsx:78-80` |

<a id="interface-PRUNE_SUMMARY_TYPE"></a>

**`PRUNE_SUMMARY_TYPE`** · `src/frontend/features/pi/PrunedContext.tsx:25` · constant · ×1 files · ×2 uses

```tsx
export const PRUNE_SUMMARY_TYPE
```

<a id="interface-PrunedBox"></a>

**`PrunedBox`** · `src/frontend/features/pi/PrunedContext.tsx:325-332` · function · ×1 files · ×2 uses

```tsx
export function PrunedBox({ callIds, children }: { callIds: string[]; children: ReactNode })
```

Pruned calls brought back while their summary is open: one dashed box per run.

<a id="interface-PrunedProvider"></a>

**`PrunedProvider`** · `src/frontend/features/pi/PrunedContext.tsx:216-218` · function · ×1 files · ×2 uses

```tsx
export function PrunedProvider({ store, children }: { store: PrunedStore; children: ReactNode })
```

<a id="interface-PrunedState"></a>

**`PrunedState`** · `src/frontend/features/pi/PrunedContext.tsx:155-157` · interface · ×1 files · ×3 uses

```tsx
export interface PrunedState extends PrunedCall
```

A pruned call as an answer shows it: hidden while its summary is closed, boxed while open.

<a id="interface-PrunedStore"></a>

**`PrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:159-171` · interface · ×1 files · ×1 uses

```tsx
export interface PrunedStore
```

<a id="interface-Turn"></a>

**`Turn`** · `src/frontend/features/pi/PrunedContext.tsx:20-23` · interface · ×1 files · ×1 uses

```tsx
export interface Turn
```

One prompt and everything up to the next: `messages[start, end)`, `start` the prompt (or a compaction).

<a id="interface-createPrunedStore"></a>

**`createPrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:173-206` · function · ×1 files · ×1 uses

```tsx
export function createPrunedStore(): PrunedStore
```

<a id="interface-holdInPlace"></a>

**`holdInPlace`** · `src/frontend/features/pi/PrunedContext.tsx:254-272` · function · ×1 files · ×1 uses

```tsx
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.

<a id="interface-prunedIndex"></a>

**`prunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:96-152` · function · ×1 files · ×1 uses

```tsx
export function prunedIndex(messages: readonly AgentMessage[], turns: readonly Turn[]): PrunedIndex
```

Every pruned call and every summary of `messages`, with the answers (`turns`) its calls sit in.

<a id="interface-useCharsPerToken"></a>

**`useCharsPerToken`** · `src/frontend/features/pi/PrunedContext.tsx:211-214` · function · ×1 files · ×1 uses

```tsx
export function useCharsPerToken(): number
```

The session model's characters per token, for token estimates outside the pruned rows (e.g. folds).

<a id="interface-usePrunedStates"></a>

**`usePrunedStates`** · `src/frontend/features/pi/PrunedContext.tsx:224-246` · function · ×1 files · ×1 uses

```tsx
export function usePrunedStates(callIds: readonly string[]): ReadonlyMap<string, PrunedState>
```

The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only these
calls' states, so a prune or a toggle elsewhere leaves this answer's render alone.

<a id="interface-PrunedCall"></a>

**`PrunedCall`** · `src/frontend/features/pi/PrunedContext.tsx:33-36` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedCall
```

A pruned call: the summary that replaced it (its key) and its short ref (`t142`), empty for older summaries.

<a id="interface-PrunedIndex"></a>

**`PrunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:51-54` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedIndex
```

<a id="interface-PrunedSummaryInfo"></a>

**`PrunedSummaryInfo`** · `src/frontend/features/pi/PrunedContext.tsx:38-49` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedSummaryInfo
```

<a id="interface-cleanSummary"></a>

**`cleanSummary`** · `src/frontend/features/pi/PrunedContext.tsx:86-88` · function · ×0 files · ×0 uses

```tsx
export function cleanSummary(text: string): string
```

The summary's own text: the extension wraps it in a tag, heads it with its range and older ones end in a refs footer.

<a id="interface-isPruneSummary"></a>

**`isPruneSummary`** · `src/frontend/features/pi/PrunedContext.tsx:62-64` · function · ×0 files · ×0 uses

```tsx
export function isPruneSummary(message: AgentMessage): boolean
```

<a id="interface-summaryKey"></a>

**`summaryKey`** · `src/frontend/features/pi/PrunedContext.tsx:78-80` · function · ×0 files · ×0 uses

```tsx
export function summaryKey(message: CustomMessage): string | undefined
```

A summary's key: its first call's id, unique as a call is pruned once.
