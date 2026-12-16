# `src/frontend/features/pi/FoldedContext.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FoldRow`](#interface-FoldRow) | function | ×1 | ×1 | A fold's row: one line while closed; open, its summary and ledger, with its turns back above it. | `src/frontend/features/pi/FoldedContext.tsx:154-188` |
| [`foldIndex`](#interface-foldIndex) | function | ×1 | ×1 | The folds on this branch: a fold whose user messages are not in `messages` is from another branch and left out. | `src/frontend/features/pi/FoldedContext.tsx:53-103` |
| [`foldRows`](#interface-foldRows) | function | ×1 | ×1 | The fold rows to show before each turn index: the first shown turn after a fold's range, `turnCount` for after the… | `src/frontend/features/pi/FoldedContext.tsx:126-139` |
| [`foldsCovering`](#interface-foldsCovering) | function | ×1 | ×1 | The folds to open so turn `turn` shows, outermost first. | `src/frontend/features/pi/FoldedContext.tsx:142-151` |
| [`hiddenTurns`](#interface-hiddenTurns) | function | ×1 | ×1 | Turn indices hidden while the folds in `open` are open: a closed fold hides its range, an open one only its closed… | `src/frontend/features/pi/FoldedContext.tsx:106-120` |
| [`FOLD_TYPE`](#interface-FOLD_TYPE) | constant | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:23` |
| [`FoldIndex`](#interface-FoldIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:41-45` |
| [`FoldInfo`](#interface-FoldInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:25-39` |

<a id="interface-FoldRow"></a>

**`FoldRow`** · `src/frontend/features/pi/FoldedContext.tsx:154-188` · function · ×1 files · ×1 uses

```tsx
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo; open: boolean; onToggle: (id: string) => void })
```

A fold's row: one line while closed; open, its summary and ledger, with its turns back above it.

<a id="interface-foldIndex"></a>

**`foldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:53-103` · function · ×1 files · ×1 uses

```tsx
export function foldIndex(messages: readonly AgentMessage[], turns: readonly Turn[]): FoldIndex
```

The folds on this branch: a fold whose user messages are not in `messages` is from another branch and left out.

<a id="interface-foldRows"></a>

**`foldRows`** · `src/frontend/features/pi/FoldedContext.tsx:126-139` · function · ×1 files · ×1 uses

```tsx
export function foldRows(index: FoldIndex, open: ReadonlySet<string>, turnCount: number, hidden: ReadonlySet<number> = hiddenTurns(index, open)): Map<number, FoldInfo[]>
```

The fold rows to show before each turn index: the first shown turn after a fold's range, `turnCount` for after the last.
Top-level folds always, a child only while its parent is open; an inner row comes before its outer one.

<a id="interface-foldsCovering"></a>

**`foldsCovering`** · `src/frontend/features/pi/FoldedContext.tsx:142-151` · function · ×1 files · ×1 uses

```tsx
export function foldsCovering(index: FoldIndex, turn: number): string[]
```

The folds to open so turn `turn` shows, outermost first.

<a id="interface-hiddenTurns"></a>

**`hiddenTurns`** · `src/frontend/features/pi/FoldedContext.tsx:106-120` · function · ×1 files · ×1 uses

```tsx
export function hiddenTurns(index: FoldIndex, open: ReadonlySet<string>): Set<number>
```

Turn indices hidden while the folds in `open` are open: a closed fold hides its range, an open one only its closed children's.

<a id="interface-FOLD_TYPE"></a>

**`FOLD_TYPE`** · `src/frontend/features/pi/FoldedContext.tsx:23` · constant · ×0 files · ×0 uses

```tsx
export const FOLD_TYPE
```

<a id="interface-FoldIndex"></a>

**`FoldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:41-45` · interface · ×0 files · ×0 uses

```tsx
export interface FoldIndex
```

<a id="interface-FoldInfo"></a>

**`FoldInfo`** · `src/frontend/features/pi/FoldedContext.tsx:25-39` · interface · ×0 files · ×0 uses

```tsx
export interface FoldInfo
```
