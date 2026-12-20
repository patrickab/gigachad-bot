# `src/frontend/features/pi/FoldedContext.tsx`

Folded context: finished conversation topics pi-context-prune folded out of what the model sees…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FOLD_TYPE`](#interface-FOLD_TYPE) | constant | ×1 | ×1 |  | `src/frontend/features/pi/FoldedContext.tsx:25` |
| [`FoldContent`](#interface-FoldContent) | interface | ×1 | ×1 | What a fold's row shows; an unplaced fold (no turn range) has only this. | `src/frontend/features/pi/FoldedContext.tsx:28-38` |
| [`FoldRow`](#interface-FoldRow) | function | ×1 | ×2 | A fold's row: one line while closed; open, its summary and ledger, with its turns back above it. An unplaced fold… | `src/frontend/features/pi/FoldedContext.tsx:199-234` |
| [`foldRows`](#interface-foldRows) | function | ×1 | ×1 | The fold rows to show before each turn index: the first shown turn after a fold's range, `turnCount` for after the… | `src/frontend/features/pi/FoldedContext.tsx:168-181` |
| [`foldsCovering`](#interface-foldsCovering) | function | ×1 | ×1 | The folds to open so turn `turn` shows, outermost first. | `src/frontend/features/pi/FoldedContext.tsx:184-193` |
| [`hiddenTurns`](#interface-hiddenTurns) | function | ×1 | ×1 | Turn indices hidden while the folds in `open` are open: a closed fold hides its range, an open one only its closed… | `src/frontend/features/pi/FoldedContext.tsx:148-162` |
| [`threadFoldIndex`](#interface-threadFoldIndex) | function | ×1 | ×1 | The folds of a thread's `custom/context-fold` items. `promptTurns` holds, per user message in order, the index of the… | `src/frontend/features/pi/FoldedContext.tsx:82-97` |
| [`FoldIndex`](#interface-FoldIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:47-51` |
| [`FoldInfo`](#interface-FoldInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:40-45` |
| [`ThreadFoldIndex`](#interface-ThreadFoldIndex) | interface | ×0 | ×0 | The folds of a thread: placed ones, and per fold item id the folds it holds that name no turns. | `src/frontend/features/pi/FoldedContext.tsx:59-61` |

<a id="interface-FOLD_TYPE"></a>

**`FOLD_TYPE`** · `src/frontend/features/pi/FoldedContext.tsx:25` · constant · ×1 files · ×1 uses

```tsx
export const FOLD_TYPE
```

<a id="interface-FoldContent"></a>

**`FoldContent`** · `src/frontend/features/pi/FoldedContext.tsx:28-38` · interface · ×1 files · ×1 uses

```tsx
export interface FoldContent
```

What a fold's row shows; an unplaced fold (no turn range) has only this.

<a id="interface-FoldRow"></a>

**`FoldRow`** · `src/frontend/features/pi/FoldedContext.tsx:199-234` · function · ×1 files · ×2 uses

```tsx
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo | FoldContent; open: boolean; onToggle: (id: string) => void })
```

A fold's row: one line while closed; open, its summary and ledger, with its turns back above it. An unplaced fold counts no turns.

<a id="interface-foldRows"></a>

**`foldRows`** · `src/frontend/features/pi/FoldedContext.tsx:168-181` · function · ×1 files · ×1 uses

```tsx
export function foldRows(index: FoldIndex, open: ReadonlySet<string>, turnCount: number, hidden: ReadonlySet<number> = hiddenTurns(index, open)): Map<number, FoldInfo[]>
```

The fold rows to show before each turn index: the first shown turn after a fold's range, `turnCount` for after the last.
Top-level folds always, a child only while its parent is open; an inner row comes before its outer one.

<a id="interface-foldsCovering"></a>

**`foldsCovering`** · `src/frontend/features/pi/FoldedContext.tsx:184-193` · function · ×1 files · ×1 uses

```tsx
export function foldsCovering(index: FoldIndex, turn: number): string[]
```

The folds to open so turn `turn` shows, outermost first.

<a id="interface-hiddenTurns"></a>

**`hiddenTurns`** · `src/frontend/features/pi/FoldedContext.tsx:148-162` · function · ×1 files · ×1 uses

```tsx
export function hiddenTurns(index: FoldIndex, open: ReadonlySet<string>): Set<number>
```

Turn indices hidden while the folds in `open` are open: a closed fold hides its range, an open one only its closed children's.

<a id="interface-threadFoldIndex"></a>

**`threadFoldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:82-97` · function · ×1 files · ×1 uses

```tsx
export function threadFoldIndex(items: readonly ThreadItem[], promptTurns: readonly number[]): ThreadFoldIndex
```

The folds of a thread's `custom/context-fold` items. `promptTurns` holds, per user message in order, the index of the turn it
opens; a fold naming a user message past them is from another branch and left out.

<a id="interface-FoldIndex"></a>

**`FoldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:47-51` · interface · ×0 files · ×0 uses

```tsx
export interface FoldIndex
```

<a id="interface-FoldInfo"></a>

**`FoldInfo`** · `src/frontend/features/pi/FoldedContext.tsx:40-45` · interface · ×0 files · ×0 uses

```tsx
export interface FoldInfo extends FoldContent
```

<a id="interface-ThreadFoldIndex"></a>

**`ThreadFoldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:59-61` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadFoldIndex extends FoldIndex
```

The folds of a thread: placed ones, and per fold item id the folds it holds that name no turns.
