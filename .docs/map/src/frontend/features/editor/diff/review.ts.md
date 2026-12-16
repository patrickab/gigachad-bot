# `src/frontend/features/editor/diff/review.ts`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewNote`](#interface-ReviewNote) | interface | ×6 | ×15 |  | `src/frontend/features/editor/diff/review.ts:20-23` |
| [`ReviewSide`](#interface-ReviewSide) | type | ×3 | ×4 |  | `src/frontend/features/editor/diff/review.ts:5` |
| [`NoteAnchor`](#interface-NoteAnchor) | interface | ×2 | ×2 | Original line identity and quoted diff context. | `src/frontend/features/editor/diff/review.ts:8-18` |
| [`anchorAt`](#interface-anchorAt) | function | ×1 | ×1 | Anchor at `lines[index]`, quoting neighbours within the same hunk. | `src/frontend/features/editor/diff/review.ts:30-41` |
| [`formatReview`](#interface-formatReview) | function | ×1 | ×1 | Format current locations and context, explicitly marking unresolved original locations. | `src/frontend/features/editor/diff/review.ts:81-95` |
| [`locateNote`](#interface-locateNote) | function | ×1 | ×2 | Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated. | `src/frontend/features/editor/diff/review.ts:44-78` |
| [`useReviewNotes`](#interface-useReviewNotes) | function | ×1 | ×1 | Persist pending notes per worktree across remounts and reloads. | `src/frontend/features/editor/diff/review.ts:114-125` |
| [`discardReviewNotes`](#interface-discardReviewNotes) | function | ×0 | ×0 | Discard pending notes for a removed worktree. | `src/frontend/features/editor/diff/review.ts:109-111` |

<a id="interface-ReviewNote"></a>

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:20-23` · interface · ×6 files · ×15 uses

```ts
export interface ReviewNote extends NoteAnchor
```

<a id="interface-ReviewSide"></a>

**`ReviewSide`** · `src/frontend/features/editor/diff/review.ts:5` · type · ×3 files · ×4 uses

```ts
export type ReviewSide
```

<a id="interface-NoteAnchor"></a>

**`NoteAnchor`** · `src/frontend/features/editor/diff/review.ts:8-18` · interface · ×2 files · ×2 uses

```ts
export interface NoteAnchor
```

Original line identity and quoted diff context.

<a id="interface-anchorAt"></a>

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:30-41` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

Anchor at `lines[index]`, quoting neighbours within the same hunk.

<a id="interface-formatReview"></a>

**`formatReview`** · `src/frontend/features/editor/diff/review.ts:81-95` · function · ×1 files · ×1 uses

```ts
export function formatReview(notes: ReviewNote[], patches: Record<string, PatchLine[] | null | undefined>): string
```

Format current locations and context, explicitly marking unresolved original locations.

<a id="interface-locateNote"></a>

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:44-78` · function · ×1 files · ×2 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated.

<a id="interface-useReviewNotes"></a>

**`useReviewNotes`** · `src/frontend/features/editor/diff/review.ts:114-125` · function · ×1 files · ×1 uses

```ts
export function useReviewNotes(root: string)
```

Persist pending notes per worktree across remounts and reloads.

<a id="interface-discardReviewNotes"></a>

**`discardReviewNotes`** · `src/frontend/features/editor/diff/review.ts:109-111` · function · ×0 files · ×0 uses

```ts
export function discardReviewNotes(root: string): void
```

Discard pending notes for a removed worktree.
