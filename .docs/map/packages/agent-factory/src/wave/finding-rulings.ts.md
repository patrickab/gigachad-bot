# `packages/agent-factory/src/wave/finding-rulings.ts`

Decides what an orchestrator's rulings on disputed review findings mean for a wave's reviews.

Whoever fixes may reject a reviewer's finding while the reviewer keeps it open; the wave's orchestrator (the agent that plans its tasks) then rules whether it must be fixed. The reviewer's verdict stays as given, so every step that asks whether a review passed has to come here to count the waived findings.

Consumes:
- The reviews in the wave's fold, with the fixer's answers, what the reviewer said of earlier findings and the rulings
- The contract of the orchestrator's ruling hand-over and the check of finding ids

Provides:
- The one rule for whether a review counts as approved, and since when
- Which disputed findings of a review the orchestrator still has to rule on
- The findings a review leaves open, the rulings that hold for them, and the waived ones as a later review is told of them
- The wave's last rejection that was recorded for a ruling and not yet acted on
- The check that refuses a ruling hand-over unless it names each given finding exactly once

Invariants:
- A dispute is a rejecting finding that was rejected by the fixer, kept open by the reviewer and never ruled on for the same task or wave
- A rejected review becomes an approval only when its ruling waived something and no rejecting finding is left

Facts:
- Only a wave with a goal and a plan has disputes to rule on, and a review already ruled on has none
- A waiver removes a finding only from the review it was given on, while `rulingsOnStanding` also returns rulings given on earlier reviews
- A rejection counts as acted on once a `stage` event follows the last `review` event

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findingsToRuleOn`](#interface-findingsToRuleOn) | function | ×5 | ×5 | The disputed findings of `review` the wave's orchestrator is to rule on; none without one, or once its turn on the… | `packages/agent-factory/src/wave/finding-rulings.ts:52-62` |
| [`isApproved`](#interface-isApproved) | constant | ×4 | ×10 | Whether `review` counts as an approval, the one rule for every step that asks for one. | `packages/agent-factory/src/wave/finding-rulings.ts:37` |
| [`standingFindings`](#interface-standingFindings) | function | ×4 | ×8 | The findings `review` leaves open: all but those its ruling waived. | `packages/agent-factory/src/wave/finding-rulings.ts:23-25` |
| [`rulingsOnStanding`](#interface-rulingsOnStanding) | function | ×2 | ×4 | The rulings that hold for what `review` leaves open, one given on an earlier review included. | `packages/agent-factory/src/wave/finding-rulings.ts:46-49` |
| [`RuleOnFindingsGiven`](#interface-RuleOnFindingsGiven) | type | ×1 | ×1 | What a turn on disputed findings gives its check: their ids. | `packages/agent-factory/src/wave/finding-rulings.ts:17` |
| [`approvedAt`](#interface-approvedAt) | function | ×1 | ×1 | When `review` became an approval: as it was given, or by the ruling that waived all that rejected; null: it is none. | `packages/agent-factory/src/wave/finding-rulings.ts:28-34` |
| [`checkRuleOnFindings`](#interface-checkRuleOnFindings) | constant | ×1 | ×1 | Refuses rulings that do not name each disputed finding the turn gave exactly once. | `packages/agent-factory/src/wave/finding-rulings.ts:84-88` |
| [`pendingRejection`](#interface-pendingRejection) | function | ×1 | ×1 | The wave's last review when it rejected and the wave did not act on it yet: it was recorded for its orchestrator to… | `packages/agent-factory/src/wave/finding-rulings.ts:76-81` |
| [`waivedFindings`](#interface-waivedFindings) | function | ×1 | ×2 | The findings rulings on `reviews` waived, as a later review is told of them. | `packages/agent-factory/src/wave/finding-rulings.ts:65-73` |

<a id="interface-findingsToRuleOn"></a>

**`findingsToRuleOn`** · `packages/agent-factory/src/wave/finding-rulings.ts:52-62` · function · ×5 files · ×5 uses

```ts
export function findingsToRuleOn(fold: Pick<WaveFold, "goal" | "plan" | "reviews" | "taskReviews">, review: RuledReview): Finding[]
```

The disputed findings of `review` the wave's orchestrator is to rule on; none without one, or once its turn on the review ended.

<a id="interface-isApproved"></a>

**`isApproved`** · `packages/agent-factory/src/wave/finding-rulings.ts:37` · constant · ×4 files · ×10 uses

```ts
export const isApproved
```

Whether `review` counts as an approval, the one rule for every step that asks for one.

<a id="interface-standingFindings"></a>

**`standingFindings`** · `packages/agent-factory/src/wave/finding-rulings.ts:23-25` · function · ×4 files · ×8 uses

```ts
export function standingFindings(review: Pick<RuledReview, "findings" | "ruled">): Finding[]
```

The findings `review` leaves open: all but those its ruling waived.

<a id="interface-rulingsOnStanding"></a>

**`rulingsOnStanding`** · `packages/agent-factory/src/wave/finding-rulings.ts:46-49` · function · ×2 files · ×4 uses

```ts
export function rulingsOnStanding(fold: Pick<WaveFold, "reviews" | "taskReviews">, review: RuledReview): FindingRuling[]
```

The rulings that hold for what `review` leaves open, one given on an earlier review included.

<a id="interface-RuleOnFindingsGiven"></a>

**`RuleOnFindingsGiven`** · `packages/agent-factory/src/wave/finding-rulings.ts:17` · type · ×1 files · ×1 uses

```ts
export type RuleOnFindingsGiven
```

What a turn on disputed findings gives its check: their ids.

<a id="interface-approvedAt"></a>

**`approvedAt`** · `packages/agent-factory/src/wave/finding-rulings.ts:28-34` · function · ×1 files · ×1 uses

```ts
export function approvedAt(review: RuledReview & { at: string }): string | null
```

When `review` became an approval: as it was given, or by the ruling that waived all that rejected; null: it is none.

<a id="interface-checkRuleOnFindings"></a>

**`checkRuleOnFindings`** · `packages/agent-factory/src/wave/finding-rulings.ts:84-88` · constant · ×1 files · ×1 uses

```ts
export const checkRuleOnFindings
```

Refuses rulings that do not name each disputed finding the turn gave exactly once.

<a id="interface-pendingRejection"></a>

**`pendingRejection`** · `packages/agent-factory/src/wave/finding-rulings.ts:76-81` · function · ×1 files · ×1 uses

```ts
export function pendingRejection({ fold, events }: Pick<WaveFile, "fold" | "events">): WaveFinalReview | null
```

The wave's last review when it rejected and the wave did not act on it yet: it was recorded for its orchestrator to rule on.

<a id="interface-waivedFindings"></a>

**`waivedFindings`** · `packages/agent-factory/src/wave/finding-rulings.ts:65-73` · function · ×1 files · ×2 uses

```ts
export function waivedFindings(reviews: readonly JudgedReview[]): FindingToSettle[]
```

The findings rulings on `reviews` waived, as a later review is told of them.
