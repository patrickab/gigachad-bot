# `src/frontend/features/factory/ReviewStep.tsx`

One code review as a timeline row with its findings, plus the row styles the factory timelines share

Tasks and waves record their reviews in different shapes. Both are mapped onto the one shape defined here, so a review looks the same in a task's timeline and in a wave's outcome.

Consumes:
- Reviews already mapped to the shared shape, with the verdict put into words by the caller

Provides:
- A review row with model, usage, cost, duration and verdict, and its findings (place, severity, markdown text) in a disclosure
- One wording for reviews that ended without a verdict
- Row, label and output styles for the gate and merge rows drawn beside a review

Facts:
- The shared shape has no UI checks and no reviewer report, so neither shows in this row
- The findings disclosure is titled with their number only, not their severities
- A failure status it does not know shows as it is, an empty one as "failed"

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskTimeline.tsx`](TaskTimeline.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](WaveOutcome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KIND_CLASS`](#interface-KIND_CLASS) | constant | ×2 | ×4 |  | `src/frontend/features/factory/ReviewStep.tsx:15` |
| [`METER_CLASS`](#interface-METER_CLASS) | constant | ×2 | ×2 |  | `src/frontend/features/factory/ReviewStep.tsx:16` |
| [`OUTPUT_CLASS`](#interface-OUTPUT_CLASS) | constant | ×2 | ×3 |  | `src/frontend/features/factory/ReviewStep.tsx:18` |
| [`ROW_CLASS`](#interface-ROW_CLASS) | constant | ×2 | ×4 |  | `src/frontend/features/factory/ReviewStep.tsx:14` |
| [`ReviewStep`](#interface-ReviewStep) | function | ×2 | ×2 | A review: model, usage, duration and verdict, then `action` (a link to its session), its findings open when `open`. | `src/frontend/features/factory/ReviewStep.tsx:51-83` |
| [`SUMMARY_CLASS`](#interface-SUMMARY_CLASS) | constant | ×2 | ×5 |  | `src/frontend/features/factory/ReviewStep.tsx:17` |
| [`Verdict`](#interface-Verdict) | function | ×2 | ×6 |  | `src/frontend/features/factory/ReviewStep.tsx:34-36` |
| [`reviewFailure`](#interface-reviewFailure) | function | ×2 | ×2 | What a failed review's status means; an unknown status as it is. | `src/frontend/features/factory/ReviewStep.tsx:30-32` |
| [`ShownReview`](#interface-ShownReview) | interface | ×1 | ×1 | One review as a timeline row shows it, whether of a task's round or of a wave. | `src/frontend/features/factory/ReviewStep.tsx:39-48` |

<a id="interface-KIND_CLASS"></a>

**`KIND_CLASS`** · `src/frontend/features/factory/ReviewStep.tsx:15` · constant · ×2 files · ×4 uses

```tsx
export const KIND_CLASS
```

<a id="interface-METER_CLASS"></a>

**`METER_CLASS`** · `src/frontend/features/factory/ReviewStep.tsx:16` · constant · ×2 files · ×2 uses

```tsx
export const METER_CLASS
```

<a id="interface-OUTPUT_CLASS"></a>

**`OUTPUT_CLASS`** · `src/frontend/features/factory/ReviewStep.tsx:18` · constant · ×2 files · ×3 uses

```tsx
export const OUTPUT_CLASS
```

<a id="interface-ROW_CLASS"></a>

**`ROW_CLASS`** · `src/frontend/features/factory/ReviewStep.tsx:14` · constant · ×2 files · ×4 uses

```tsx
export const ROW_CLASS
```

<a id="interface-ReviewStep"></a>

**`ReviewStep`** · `src/frontend/features/factory/ReviewStep.tsx:51-83` · function · ×2 files · ×2 uses

```tsx
export function ReviewStep({ review, open, action }: { review: ShownReview; open: boolean; action?: ReactNode })
```

A review: model, usage, duration and verdict, then `action` (a link to its session), its findings open when `open`.

<a id="interface-SUMMARY_CLASS"></a>

**`SUMMARY_CLASS`** · `src/frontend/features/factory/ReviewStep.tsx:17` · constant · ×2 files · ×5 uses

```tsx
export const SUMMARY_CLASS
```

<a id="interface-Verdict"></a>

**`Verdict`** · `src/frontend/features/factory/ReviewStep.tsx:34-36` · function · ×2 files · ×6 uses

```tsx
export function Verdict({ ok, children }: { ok: boolean; children: string })
```

<a id="interface-reviewFailure"></a>

**`reviewFailure`** · `src/frontend/features/factory/ReviewStep.tsx:30-32` · function · ×2 files · ×2 uses

```tsx
export function reviewFailure(status: string): string
```

What a failed review's status means; an unknown status as it is.

<a id="interface-ShownReview"></a>

**`ShownReview`** · `src/frontend/features/factory/ReviewStep.tsx:39-48` · interface · ×1 files · ×1 uses

```tsx
export interface ShownReview
```

One review as a timeline row shows it, whether of a task's round or of a wave.
