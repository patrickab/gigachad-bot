# `packages/agent-factory/src/task/land-hook.ts`

What follows a landing once a target branch fast-forwarded: a plan's landing (`plans.finish`) and a lone task's merge…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pushLanded`](#interface-pushLanded) | function | ×3 | ×3 | Pushes `branch`, landed at `commit`, to its upstream; null with `push: false`. | `packages/agent-factory/src/task/land-hook.ts:144-151` |
| [`startLandHook`](#interface-startLandHook) | function | ×3 | ×3 | Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to run… | `packages/agent-factory/src/task/land-hook.ts:114-125` |
| [`LandHookEnd`](#interface-LandHookEnd) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/land-hook.ts:48-55` |
| [`endedLandHooksOf`](#interface-endedLandHooksOf) | function | ×1 | ×1 | The ended hooks `origin` declared. | `packages/agent-factory/src/task/land-hook.ts:166-177` |
| [`landHooksDir`](#interface-landHooksDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/land-hook.ts:66` |
| [`pushPlanBranch`](#interface-pushPlanBranch) | function | ×1 | ×1 | Pushes `commit` as `refs/heads/&lt;branch>` to the remote of `target`'s upstream; answers the pushed ref… | `packages/agent-factory/src/task/land-hook.ts:157-163` |
| [`LandHook`](#interface-LandHook) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/land-hook.ts:26-38` |
| [`PushOutcome`](#interface-PushOutcome) | interface | ×0 | ×0 | What a landing's push did. | `packages/agent-factory/src/task/land-hook.ts:41-46` |
| [`landHookEnv`](#interface-landHookEnv) | function | ×0 | ×0 | The variables the hook's commands get on top of the caller's environment. | `packages/agent-factory/src/task/land-hook.ts:90-93` |

<a id="interface-pushLanded"></a>

**`pushLanded`** · `packages/agent-factory/src/task/land-hook.ts:144-151` · function · ×3 files · ×3 uses

```ts
export async function pushLanded(repo: string, branch: string, commit: string, config: FactoryConfig): Promise<PushOutcome | null>
```

Pushes `branch`, landed at `commit`, to its upstream; null with `push: false`.

<a id="interface-startLandHook"></a>

**`startLandHook`** · `packages/agent-factory/src/task/land-hook.ts:114-125` · function · ×3 files · ×3 uses

```ts
export async function startLandHook(hook: LandHook, env: RunnerEnv): Promise<void>
```

Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to
run or tell (no commands, no refused push): no start.

<a id="interface-LandHookEnd"></a>

**`LandHookEnd`** · `packages/agent-factory/src/task/land-hook.ts:48-55` · interface · ×1 files · ×2 uses

```ts
export interface LandHookEnd extends LandHook
```

<a id="interface-endedLandHooksOf"></a>

**`endedLandHooksOf`** · `packages/agent-factory/src/task/land-hook.ts:166-177` · function · ×1 files · ×1 uses

```ts
export async function endedLandHooksOf(origin: string): Promise<LandHookEnd[]>
```

The ended hooks `origin` declared.

<a id="interface-landHooksDir"></a>

**`landHooksDir`** · `packages/agent-factory/src/task/land-hook.ts:66` · constant · ×1 files · ×1 uses

```ts
export const landHooksDir
```

<a id="interface-pushPlanBranch"></a>

**`pushPlanBranch`** · `packages/agent-factory/src/task/land-hook.ts:157-163` · function · ×1 files · ×1 uses

```ts
export async function pushPlanBranch(repo: string, branch: string, target: string, commit: string, config: FactoryConfig): Promise<string>
```

Pushes `commit` as `refs/heads/<branch>` to the remote of `target`'s upstream; answers the pushed ref
(`<remote>/<branch> at <commit>`) or why it was not pushed.

<a id="interface-LandHook"></a>

**`LandHook`** · `packages/agent-factory/src/task/land-hook.ts:26-38` · interface · ×0 files · ×0 uses

```ts
export interface LandHook
```

<a id="interface-PushOutcome"></a>

**`PushOutcome`** · `packages/agent-factory/src/task/land-hook.ts:41-46` · interface · ×0 files · ×0 uses

```ts
export interface PushOutcome
```

What a landing's push did.

<a id="interface-landHookEnv"></a>

**`landHookEnv`** · `packages/agent-factory/src/task/land-hook.ts:90-93` · function · ×0 files · ×0 uses

```ts
export function landHookEnv(hook: LandHook): Record<string, string>
```

The variables the hook's commands get on top of the caller's environment.
