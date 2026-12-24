# `packages/memory-store/ts/repo_map/explore/judge-pass.ts`

The judge pass: scouts that found nothing themselves try to refute each proposed finding in the current source and…

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](../populate/measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](../populate/pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report-block.ts`](../populate/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](../populate/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`judgeFindings`](#interface-judgeFindings) | function | ×1 | ×1 | Has every proposed finding in the scope judged; the outcome also holds what judges of an aborted run settled. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:35-61` |
| [`planJudgement`](#interface-planJudgement) | function | ×1 | ×1 | The groups judges would get now; judges an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:64-68` |

<a id="interface-judgeFindings"></a>

**`judgeFindings`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:35-61` · function · ×1 files · ×1 uses

```ts
export async function judgeFindings(options: ExplorePassOptions): Promise<JudgeOutcome>
```

Has every proposed finding in the scope judged; the outcome also holds what judges of an aborted run settled.

<a id="interface-planJudgement"></a>

**`planJudgement`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:64-68` · function · ×1 files · ×1 uses

```ts
export async function planJudgement(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<JudgePlan>
```

The groups judges would get now; judges an aborted run left open are not waited for.
