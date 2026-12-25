# `packages/agent-factory/src/task/land-hook.ts`

Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands.

Once a plan, a lone task, a wave or a workspace has landed, the target is pushed, unless `push: false` is set or it has no upstream, and the commands of `hooks.after_land` run in a detached process, so they may outlive whoever landed; a wave or workspace triggers this only on the repository's default branch. Merges into a wave's or plan's own branch trigger none of this. The session that declared a plan's, wave's or task's landing is told of the hook's end and of a refused push in one notice; a workspace's landing names no session, so nobody is told.

Consumes:
- The repository's factory config: `push` and the after-land commands
- The branch's upstream as git tracks it
- The background job framework, for the runner's lock, start and state

Provides:
- A push outcome worded for the task record and plan result; a refused push is reported, never thrown
- A push of a plan's central branch to the target's remote, so another repository's plan can pin its commit
- At most one hook run per landing, also across restarts
- The ended hooks of a session with exit code and last output lines, for its notices

Invariants:
- The hook id derives from repository, branch and commit, and its declaration is created exclusively before the job starts
- The runner writes the exit file before it gives up its lock, else an ended hook would read as interrupted

State:
- `land-hooks/` in the factory home: `<id>.json` the declaration, `<id>.log` the output, `<id>.exit` the exit code

Facts:
- A landing's push sends the landed commit, not the branch by name, so an unchecked commit made on the branch meanwhile stays local; a plan's central branch is pushed at its exact commit too
- Git refuses the push of a commit older than the upstream's; when the tracking ref already holds the commit, a later landing took it along and the outcome is pushed, not refused
- The push takes no merge lock
- The file is also the runner process: started directly with a hook id it runs that hook's commands
- A start that fails removes the declaration again, so a later start can run the hook
- A refused push starts a job even without commands: it only carries the notice
- Commands run in order and stop at the first failure; one that cannot be started counts as exit 127
- Git's credentials prompt is turned off for pushes, since nobody could answer it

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
| [`pushLanded`](#interface-pushLanded) | function | ×3 | ×3 | Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. | `packages/agent-factory/src/task/land-hook.ts:159-168` |
| [`startLandHook`](#interface-startLandHook) | function | ×3 | ×3 | Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to run… | `packages/agent-factory/src/task/land-hook.ts:115-126` |
| [`LandHookEnd`](#interface-LandHookEnd) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/land-hook.ts:49-56` |
| [`endedLandHooksOf`](#interface-endedLandHooksOf) | function | ×1 | ×1 | The ended hooks `origin` declared. | `packages/agent-factory/src/task/land-hook.ts:183-194` |
| [`landHooksDir`](#interface-landHooksDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/land-hook.ts:67` |
| [`pushPlanBranch`](#interface-pushPlanBranch) | function | ×1 | ×1 | Pushes `commit` as `refs/heads/&lt;branch>` to the remote of `target`'s upstream; answers the pushed ref… | `packages/agent-factory/src/task/land-hook.ts:174-180` |
| [`LandHook`](#interface-LandHook) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/land-hook.ts:27-39` |
| [`PushOutcome`](#interface-PushOutcome) | interface | ×0 | ×0 | What a landing's push did. | `packages/agent-factory/src/task/land-hook.ts:42-47` |
| [`landHookEnv`](#interface-landHookEnv) | function | ×0 | ×0 | The variables the hook's commands get on top of the caller's environment. | `packages/agent-factory/src/task/land-hook.ts:91-94` |

<a id="interface-pushLanded"></a>

**`pushLanded`** · `packages/agent-factory/src/task/land-hook.ts:159-168` · function · ×3 files · ×3 uses

```ts
export async function pushLanded(repo: string, branch: string, commit: string, config: FactoryConfig): Promise<PushOutcome | null>
```

Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`.

<a id="interface-startLandHook"></a>

**`startLandHook`** · `packages/agent-factory/src/task/land-hook.ts:115-126` · function · ×3 files · ×3 uses

```ts
export async function startLandHook(hook: LandHook, env: RunnerEnv): Promise<void>
```

Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to
run or tell (no commands, no refused push): no start.

<a id="interface-LandHookEnd"></a>

**`LandHookEnd`** · `packages/agent-factory/src/task/land-hook.ts:49-56` · interface · ×1 files · ×2 uses

```ts
export interface LandHookEnd extends LandHook
```

<a id="interface-endedLandHooksOf"></a>

**`endedLandHooksOf`** · `packages/agent-factory/src/task/land-hook.ts:183-194` · function · ×1 files · ×1 uses

```ts
export async function endedLandHooksOf(origin: string): Promise<LandHookEnd[]>
```

The ended hooks `origin` declared.

<a id="interface-landHooksDir"></a>

**`landHooksDir`** · `packages/agent-factory/src/task/land-hook.ts:67` · constant · ×1 files · ×1 uses

```ts
export const landHooksDir
```

<a id="interface-pushPlanBranch"></a>

**`pushPlanBranch`** · `packages/agent-factory/src/task/land-hook.ts:174-180` · function · ×1 files · ×1 uses

```ts
export async function pushPlanBranch(repo: string, branch: string, target: string, commit: string, config: FactoryConfig): Promise<string>
```

Pushes `commit` as `refs/heads/<branch>` to the remote of `target`'s upstream; answers the pushed ref
(`<remote>/<branch> at <commit>`) or why it was not pushed.

<a id="interface-LandHook"></a>

**`LandHook`** · `packages/agent-factory/src/task/land-hook.ts:27-39` · interface · ×0 files · ×0 uses

```ts
export interface LandHook
```

<a id="interface-PushOutcome"></a>

**`PushOutcome`** · `packages/agent-factory/src/task/land-hook.ts:42-47` · interface · ×0 files · ×0 uses

```ts
export interface PushOutcome
```

What a landing's push did.

<a id="interface-landHookEnv"></a>

**`landHookEnv`** · `packages/agent-factory/src/task/land-hook.ts:91-94` · function · ×0 files · ×0 uses

```ts
export function landHookEnv(hook: LandHook): Record<string, string>
```

The variables the hook's commands get on top of the caller's environment.
