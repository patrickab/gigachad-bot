# `packages/memory-store/ts/repo_map/explore/explain-pass.ts`

The exploring pass that has explainers, big-tier scouts, judge each due finding against the source and rate or close it.

An exploration is a recorded search for problems in a repository. Other passes record findings; this one sends fresh scouts of the big model tier, here called explainers, to check those whose judgement is due.

Consumes:
- The exploration plugin, which decides what is due, words an explainer's request, reads its answer and applies it
- The agents' answer contract `finding_outcomes`, by which each explainer's answer is asked
- The recorded scout runs, which survive an abort and retry once

Provides:
- The findings confirmed, rejected, closed or marked duplicate, and those of the scope left unchecked, each of these with its reason
- A plan of the groups explainers would get, empty for an exploration not started yet

Invariants:
- Rounds repeat until no finding in the scope is due; a finding its explainers missed or may still hold gets no further round, so the run ends
- An explainer's answer that cannot be read is refused; an error thrown while applying its outcomes ends the run

Facts:
- At most 10 findings per explainer; findings are grouped by area, then by boundary
- A finding shown only by commands counts for the scope by its area

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-lines.ts`](../scouting/report-lines.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`explainPass`](#interface-explainPass) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/explain-pass.ts:38-45` |

<a id="interface-explainPass"></a>

**`explainPass`** · `packages/memory-store/ts/repo_map/explore/explain-pass.ts:38-45` · constant · ×1 files · ×1 uses

```ts
export const explainPass: ExploringPass<ExplainPlan, ExplainOutcome>
```
