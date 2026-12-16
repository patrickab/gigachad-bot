# `src/frontend/features/pi/PrunedContext.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PrunedBox`](#interface-PrunedBox) | function | ×1 | ×2 | Pruned calls brought back while their summary is open: one dashed box per run. | `src/frontend/features/pi/PrunedContext.tsx:323-330` |
| [`PrunedProvider`](#interface-PrunedProvider) | function | ×1 | ×2 |  | `src/frontend/features/pi/PrunedContext.tsx:214-216` |
| [`PrunedState`](#interface-PrunedState) | interface | ×1 | ×3 | A pruned call as an answer shows it: hidden while its summary is closed, boxed while open. | `src/frontend/features/pi/PrunedContext.tsx:153-155` |
| [`createPrunedStore`](#interface-createPrunedStore) | function | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:171-204` |
| [`holdInPlace`](#interface-holdInPlace) | function | ×1 | ×1 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/pi/PrunedContext.tsx:252-270` |
| [`isPruneSummary`](#interface-isPruneSummary) | function | ×1 | ×1 |  | `src/frontend/features/pi/PrunedContext.tsx:60-62` |
| [`prunedIndex`](#interface-prunedIndex) | function | ×1 | ×1 | Every pruned call and every summary of `messages`, with the answers (`turns`) its calls sit in. | `src/frontend/features/pi/PrunedContext.tsx:94-150` |
| [`useCharsPerToken`](#interface-useCharsPerToken) | function | ×1 | ×1 | The session model's characters per token, for token estimates outside the pruned rows (e.g. folds). | `src/frontend/features/pi/PrunedContext.tsx:209-212` |
| [`usePrunedStates`](#interface-usePrunedStates) | function | ×1 | ×1 | The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only… | `src/frontend/features/pi/PrunedContext.tsx:222-244` |
| [`PRUNE_SUMMARY_TYPE`](#interface-PRUNE_SUMMARY_TYPE) | constant | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:23` |
| [`PrunedCall`](#interface-PrunedCall) | interface | ×0 | ×0 | A pruned call: the summary that replaced it (its key) and its short ref (`t142`), empty for older summaries. | `src/frontend/features/pi/PrunedContext.tsx:31-34` |
| [`PrunedIndex`](#interface-PrunedIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:49-52` |
| [`PrunedStore`](#interface-PrunedStore) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:157-169` |
| [`PrunedSummaryInfo`](#interface-PrunedSummaryInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/PrunedContext.tsx:36-47` |
| [`cleanSummary`](#interface-cleanSummary) | function | ×0 | ×0 | The summary's own text: the extension wraps it in a tag, heads it with its range and older ones end in a refs footer. | `src/frontend/features/pi/PrunedContext.tsx:84-86` |
| [`summaryKey`](#interface-summaryKey) | function | ×0 | ×0 | A summary's key: its first call's id, unique as a call is pruned once. | `src/frontend/features/pi/PrunedContext.tsx:76-78` |

<a id="interface-PrunedBox"></a>

**`PrunedBox`** · `src/frontend/features/pi/PrunedContext.tsx:323-330` · function · ×1 files · ×2 uses

```tsx
export function PrunedBox({ callIds, children }: { callIds: string[]; children: ReactNode })
```

Pruned calls brought back while their summary is open: one dashed box per run.

<a id="interface-PrunedProvider"></a>

**`PrunedProvider`** · `src/frontend/features/pi/PrunedContext.tsx:214-216` · function · ×1 files · ×2 uses

```tsx
export function PrunedProvider({ store, children }: { store: PrunedStore; children: ReactNode })
```

<a id="interface-PrunedState"></a>

**`PrunedState`** · `src/frontend/features/pi/PrunedContext.tsx:153-155` · interface · ×1 files · ×3 uses

```tsx
export interface PrunedState extends PrunedCall
```

A pruned call as an answer shows it: hidden while its summary is closed, boxed while open.

<a id="interface-createPrunedStore"></a>

**`createPrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:171-204` · function · ×1 files · ×1 uses

```tsx
export function createPrunedStore(): PrunedStore
```

<a id="interface-holdInPlace"></a>

**`holdInPlace`** · `src/frontend/features/pi/PrunedContext.tsx:252-270` · function · ×1 files · ×1 uses

```tsx
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.

<a id="interface-isPruneSummary"></a>

**`isPruneSummary`** · `src/frontend/features/pi/PrunedContext.tsx:60-62` · function · ×1 files · ×1 uses

```tsx
export function isPruneSummary(message: AgentMessage): boolean
```

<a id="interface-prunedIndex"></a>

**`prunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:94-150` · function · ×1 files · ×1 uses

```tsx
export function prunedIndex(messages: readonly AgentMessage[], turns: readonly Turn[]): PrunedIndex
```

Every pruned call and every summary of `messages`, with the answers (`turns`) its calls sit in.

<a id="interface-useCharsPerToken"></a>

**`useCharsPerToken`** · `src/frontend/features/pi/PrunedContext.tsx:209-212` · function · ×1 files · ×1 uses

```tsx
export function useCharsPerToken(): number
```

The session model's characters per token, for token estimates outside the pruned rows (e.g. folds).

<a id="interface-usePrunedStates"></a>

**`usePrunedStates`** · `src/frontend/features/pi/PrunedContext.tsx:222-244` · function · ×1 files · ×1 uses

```tsx
export function usePrunedStates(callIds: readonly string[]): ReadonlyMap<string, PrunedState>
```

The pruned state of `callIds`, by call id; calls that were never pruned are absent. The snapshot is a string of only these
calls' states, so a prune or a toggle elsewhere leaves this answer's render alone.

<a id="interface-PRUNE_SUMMARY_TYPE"></a>

**`PRUNE_SUMMARY_TYPE`** · `src/frontend/features/pi/PrunedContext.tsx:23` · constant · ×0 files · ×0 uses

```tsx
export const PRUNE_SUMMARY_TYPE
```

<a id="interface-PrunedCall"></a>

**`PrunedCall`** · `src/frontend/features/pi/PrunedContext.tsx:31-34` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedCall
```

A pruned call: the summary that replaced it (its key) and its short ref (`t142`), empty for older summaries.

<a id="interface-PrunedIndex"></a>

**`PrunedIndex`** · `src/frontend/features/pi/PrunedContext.tsx:49-52` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedIndex
```

<a id="interface-PrunedStore"></a>

**`PrunedStore`** · `src/frontend/features/pi/PrunedContext.tsx:157-169` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedStore
```

<a id="interface-PrunedSummaryInfo"></a>

**`PrunedSummaryInfo`** · `src/frontend/features/pi/PrunedContext.tsx:36-47` · interface · ×0 files · ×0 uses

```tsx
export interface PrunedSummaryInfo
```

<a id="interface-cleanSummary"></a>

**`cleanSummary`** · `src/frontend/features/pi/PrunedContext.tsx:84-86` · function · ×0 files · ×0 uses

```tsx
export function cleanSummary(text: string): string
```

The summary's own text: the extension wraps it in a tag, heads it with its range and older ones end in a refs footer.

<a id="interface-summaryKey"></a>

**`summaryKey`** · `src/frontend/features/pi/PrunedContext.tsx:76-78` · function · ×0 files · ×0 uses

```tsx
export function summaryKey(message: CustomMessage): string | undefined
```

A summary's key: its first call's id, unique as a call is pruned once.
