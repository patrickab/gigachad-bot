# `packages/agent-factory/src/plan/plan-fix-waves.ts`

The fix waves `<plan name>/fix-<n>` of a plan, and the one that resolves a conflict of its central branch with its…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`declareConflictWave`](#interface-declareConflictWave) | function | ×2 | ×2 | The open fix wave of the plan's conflicts with its target, declared for `conflict` when there is none. One conflict is… | `packages/agent-factory/src/plan/plan-fix-waves.ts:54-77` |
| [`FixWave`](#interface-FixWave) | type | ×1 | ×4 |  | `packages/agent-factory/src/plan/plan-fix-waves.ts:24` |
| [`fixWaveOrigin`](#interface-fixWaveOrigin) | function | ×1 | ×1 | The session a new fix wave of the plan reports to: the plan's supervisor, `caller` only when its record names none. | `packages/agent-factory/src/plan/plan-fix-waves.ts:43-45` |
| [`fixWavesOf`](#interface-fixWavesOf) | function | ×1 | ×1 | The fix waves among `waves`, whatever they were declared for. | `packages/agent-factory/src/plan/plan-fix-waves.ts:27-29` |
| [`withNextFixTag`](#interface-withNextFixTag) | function | ×1 | ×1 | Runs `declare` with the plan's waves and the tag of its next fix wave; one declaration at a time, across processes. | `packages/agent-factory/src/plan/plan-fix-waves.ts:34-40` |

<a id="interface-declareConflictWave"></a>

**`declareConflictWave`** · `packages/agent-factory/src/plan/plan-fix-waves.ts:54-77` · function · ×2 files · ×2 uses

```ts
export async function declareConflictWave(plan: PlanState, conflict: SyncConflict, { env, origin }: { env: RunnerEnv; origin: string | undefined }): Promise<FixWave | null>
```

The open fix wave of the plan's conflicts with its target, declared for `conflict` when there is none. One conflict is
worked on at a time: the sync after its wave merged meets the next.
- Null when nothing is to be declared: the fix wave of this commit ended (e.g. cancelled), the two do not conflict any
  more, or no other wave of the plan is left that was not cancelled
- Throws `ProtectedConflictError` when a conflicting file is protected

<a id="interface-FixWave"></a>

**`FixWave`** · `packages/agent-factory/src/plan/plan-fix-waves.ts:24` · type · ×1 files · ×4 uses

```ts
export type FixWave
```

<a id="interface-fixWaveOrigin"></a>

**`fixWaveOrigin`** · `packages/agent-factory/src/plan/plan-fix-waves.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fixWaveOrigin(plan: PlanState, caller: string | undefined): Promise<string | undefined>
```

The session a new fix wave of the plan reports to: the plan's supervisor, `caller` only when its record names none.

<a id="interface-fixWavesOf"></a>

**`fixWavesOf`** · `packages/agent-factory/src/plan/plan-fix-waves.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function fixWavesOf(plan: PlanState, waves: readonly WaveFile[]): WaveFile[]
```

The fix waves among `waves`, whatever they were declared for.

<a id="interface-withNextFixTag"></a>

**`withNextFixTag`** · `packages/agent-factory/src/plan/plan-fix-waves.ts:34-40` · function · ×1 files · ×1 uses

```ts
export function withNextFixTag<Declared>(plan: PlanState, declare: (tag: string, waves: WaveFile[]) => Promise<Declared>): Promise<Declared>
```

Runs `declare` with the plan's waves and the tag of its next fix wave; one declaration at a time, across processes.
