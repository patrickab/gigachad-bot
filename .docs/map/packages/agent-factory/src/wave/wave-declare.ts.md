# `packages/agent-factory/src/wave/wave-declare.ts`

Declaring a wave (`declareWave`) and adding its tasks (`addWaveTasks`), with the checks of their params.

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`declareWave`](#interface-declareWave) | function | ×4 | ×4 | Declares a wave (`waves.start`) and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:118-198` |
| [`WavePlanSteps`](#interface-WavePlanSteps) | type | ×2 | ×2 | The plan steps of declaring or updating a plan's wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks… | `packages/agent-factory/src/wave/wave-declare.ts:108-115` |
| [`addWaveTasks`](#interface-addWaveTasks) | function | ×1 | ×1 | Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:201-243` |
| [`specificationIds`](#interface-specificationIds) | function | ×1 | ×1 | A `specifications` param: specification ids, duplicates dropped, order kept; undefined when not given. | `packages/agent-factory/src/wave/wave-declare.ts:79-84` |
| [`DeclareContext`](#interface-DeclareContext) | type | ×0 | ×0 | Who declares: `cwd` names the target of a wave without a plan (its checked-out branch). | `packages/agent-factory/src/wave/wave-declare.ts:105` |
| [`WaveInput`](#interface-WaveInput) | interface | ×0 | ×0 | What a wave is declared from: `waves.start`'s params, checked by its schema, its tag checked and its repo the primary… | `packages/agent-factory/src/wave/wave-declare.ts:87-102` |
| [`waveBranchName`](#interface-waveBranchName) | function | ×0 | ×0 | The wave branch of `tag` on `target`: `&lt;target>-&lt;tag with "/" as "-">`. | `packages/agent-factory/src/wave/wave-declare.ts:33-35` |

<a id="interface-declareWave"></a>

**`declareWave`** · `packages/agent-factory/src/wave/wave-declare.ts:118-198` · function · ×4 files · ×4 uses

```ts
export async function declareWave(params: WaveInput, { cwd, env, origin }: DeclareContext, planSteps: WavePlanSteps)
```

Declares a wave (`waves.start`) and pokes its runner; answers its view.

<a id="interface-WavePlanSteps"></a>

**`WavePlanSteps`** · `packages/agent-factory/src/wave/wave-declare.ts:108-115` · type · ×2 files · ×2 uses

```ts
export type WavePlanSteps
```

The plan steps of declaring or updating a plan's wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them.

<a id="interface-addWaveTasks"></a>

**`addWaveTasks`** · `packages/agent-factory/src/wave/wave-declare.ts:201-243` · function · ×1 files · ×1 uses

```ts
export async function addWaveTasks(waveId: string, tasks: unknown[], env: RunnerEnv | undefined)
```

Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view.

<a id="interface-specificationIds"></a>

**`specificationIds`** · `packages/agent-factory/src/wave/wave-declare.ts:79-84` · function · ×1 files · ×1 uses

```ts
export function specificationIds(action: string, specifications: unknown): string[] | undefined
```

A `specifications` param: specification ids, duplicates dropped, order kept; undefined when not given.

<a id="interface-DeclareContext"></a>

**`DeclareContext`** · `packages/agent-factory/src/wave/wave-declare.ts:105` · type · ×0 files · ×0 uses

```ts
export type DeclareContext
```

Who declares: `cwd` names the target of a wave without a plan (its checked-out branch).

<a id="interface-WaveInput"></a>

**`WaveInput`** · `packages/agent-factory/src/wave/wave-declare.ts:87-102` · interface · ×0 files · ×0 uses

```ts
export interface WaveInput
```

What a wave is declared from: `waves.start`'s params, checked by its schema, its tag checked and its repo the primary checkout.

<a id="interface-waveBranchName"></a>

**`waveBranchName`** · `packages/agent-factory/src/wave/wave-declare.ts:33-35` · function · ×0 files · ×0 uses

```ts
export function waveBranchName(target: string, tag: string): string
```

The wave branch of `tag` on `target`: `<target>-<tag with "/" as "-">`.
