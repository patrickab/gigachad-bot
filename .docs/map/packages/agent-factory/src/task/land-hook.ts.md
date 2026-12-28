# `packages/agent-factory/src/task/land-hook.ts`

Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands.

Once a plan, a lone task, a wave or a workspace has landed, the target is pushed, unless `push: false` is set or it has no upstream, and the commands of `hooks.after_land` run in a detached process, so they may outlive whoever landed; a wave or workspace triggers this only on the repository's default branch, and merges into a wave's or plan's own branch trigger none of this. A landing whose checks refuse its push stays on the local branch and is remembered, so that a later push carrying it upstream has to pass those checks too. The session that declared the landing (for a workspace its record's thread, when it has one) is told of the hook's end and of a refused push in one notice.

Consumes:
- The repository's factory config: `push`, the after-land commands and the configured gate commands
- The branch's upstream as git tracks it, and `upstream.ts` to fetch it, bring in what other hosts landed and run a merge's gates
- The landing's own gate requirement, handed in by the caller, which the merge with another host's landing must pass before it is pushed
- The background job framework, for the runner's lock, start and state

Provides:
- A push outcome worded for the task record and plan result; a push that git or the checks refuse is reported in it, not thrown
- That a landing push carrying an earlier landing whose checks refused its push first passes that landing's gates, also when the pushing landing has none
- A push of a plan's central branch to the target's remote, so another repository's plan can pin its commit
- At most one hook run per landing, also across restarts
- The ended hooks of a session with exit code and last output lines, for its notices, and whether one of its hooks still runs, both from one read

Invariants:
- The hook id derives from repository, branch and commit, and its declaration is created exclusively before the job starts
- The runner writes the exit file before it gives up its lock, else an ended hook would read as interrupted
- A refused landing's record is dropped only once the upstream holds its commit, the repository lost the commit, or a push holding it succeeded
- Each refused landing has a file of its own, so landings at the same time neither overwrite nor clear one another's

State:
- `land-hooks/` in the factory home: `<id>.json` the declaration, `<id>.log` the output, `<id>.exit` the exit code
- `factory-refused-pushes/<branch>/<commit>.json` in the repository's git common directory: the gates a landing needs whose checks refused its push

Facts:
- A landing's first push sends the landed commit, not the branch by name, so an unchecked commit made on the branch meanwhile is left out; after a refused one the retry pushes the branch's tip, once checked
- A plan's central branch is pushed at its exact commit too
- Git refuses the push of a commit older than the upstream's; when the tracking ref already holds the commit, a later landing took it along and the outcome is pushed, not refused
- Only a refusal by the checks of a merge is remembered, and only for a landing with gates of its own; a push that git alone refuses is not
- A merge refused by an earlier landing's gates remembers the pushing landing too, if it has gates; a refusal before any merge, on the landed commit itself, does not
- While a refused landing is on record, a push fetches the upstream first; when the commit is behind it, the merge of both is what gets checked and pushed
- A remembered change's gates naming a command the config no longer has give way to the configured `gates` and `task_gates`, else `merge_gates`: the old command could fail for ever
- Gates equal across the refused and the pushing landings run once per checked commit
- `pushPlanCentral` runs no refused landing's gates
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
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LandHookEnd`](#interface-LandHookEnd) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/land-hook.ts:63-70` |
| [`PushOutcome`](#interface-PushOutcome) | interface | ×1 | ×2 | What a push of a landing or of a plan's central branch did. | `packages/agent-factory/src/task/land-hook.ts:56-61` |
| [`landHooksDir`](#interface-landHooksDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/land-hook.ts:92` |
| [`landHooksOf`](#interface-landHooksOf) | function | ×1 | ×1 | The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers. | `packages/agent-factory/src/task/land-hook.ts:325-336` |
| [`pushLanded`](#interface-pushLanded) | function | ×1 | ×1 | Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed… | `packages/agent-factory/src/task/land-hook.ts:254-309` |
| [`pushPlanCentral`](#interface-pushPlanCentral) | function | ×1 | ×1 | Pushes `commit` as `refs/heads/&lt;branch>` to the remote of `target`'s upstream; its line is the pushed ref… | `packages/agent-factory/src/task/land-hook.ts:315-322` |
| [`startLandHook`](#interface-startLandHook) | function | ×1 | ×1 | Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to run… | `packages/agent-factory/src/task/land-hook.ts:140-151` |
| [`LandHook`](#interface-LandHook) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/land-hook.ts:35-47` |
| [`LandedPush`](#interface-LandedPush) | interface | ×0 | ×0 | What the push of a landing did. | `packages/agent-factory/src/task/land-hook.ts:50-53` |
| [`endedLandHooksOf`](#interface-endedLandHooksOf) | function | ×0 | ×0 | The ended hooks `origin` declared. | `packages/agent-factory/src/task/land-hook.ts:339-341` |
| [`landHookEnv`](#interface-landHookEnv) | function | ×0 | ×0 | The variables the hook's commands get on top of the caller's environment. | `packages/agent-factory/src/task/land-hook.ts:116-119` |

<a id="interface-LandHookEnd"></a>

**`LandHookEnd`** · `packages/agent-factory/src/task/land-hook.ts:63-70` · interface · ×1 files · ×2 uses

```ts
export interface LandHookEnd extends LandHook
```

<a id="interface-PushOutcome"></a>

**`PushOutcome`** · `packages/agent-factory/src/task/land-hook.ts:56-61` · interface · ×1 files · ×2 uses

```ts
export interface PushOutcome
```

What a push of a landing or of a plan's central branch did.

<a id="interface-landHooksDir"></a>

**`landHooksDir`** · `packages/agent-factory/src/task/land-hook.ts:92` · constant · ×1 files · ×1 uses

```ts
export const landHooksDir
```

<a id="interface-landHooksOf"></a>

**`landHooksOf`** · `packages/agent-factory/src/task/land-hook.ts:325-336` · function · ×1 files · ×1 uses

```ts
export async function landHooksOf(origin: string): Promise<{ ended: LandHookEnd[]; isRunning: boolean }>
```

The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers.

<a id="interface-pushLanded"></a>

**`pushLanded`** · `packages/agent-factory/src/task/land-hook.ts:254-309` · function · ×1 files · ×1 uses

```ts
export async function pushLanded(repo: string, branch: string, commit: string, config: FactoryConfig, gates: GateRequirement): Promise<LandedPush | null>
```

Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed
meanwhile, their commits come in and the merge of both is pushed once `gates`, those of the landing itself, passed on it.
Whatever is pushed also passes the gates of each earlier landing in it whose push was refused by its checks.

<a id="interface-pushPlanCentral"></a>

**`pushPlanCentral`** · `packages/agent-factory/src/task/land-hook.ts:315-322` · function · ×1 files · ×1 uses

```ts
export async function pushPlanCentral(repo: string, branch: string, target: string, commit: string, config: FactoryConfig): Promise<PushOutcome>
```

Pushes `commit` as `refs/heads/<branch>` to the remote of `target`'s upstream; its line is the pushed ref
(`<remote>/<branch> at <commit>`) or why it was not pushed.

<a id="interface-startLandHook"></a>

**`startLandHook`** · `packages/agent-factory/src/task/land-hook.ts:140-151` · function · ×1 files · ×1 uses

```ts
export async function startLandHook(hook: LandHook, env: RunnerEnv): Promise<void>
```

Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to
run or tell (no commands, no refused push): no start.

<a id="interface-LandHook"></a>

**`LandHook`** · `packages/agent-factory/src/task/land-hook.ts:35-47` · interface · ×0 files · ×0 uses

```ts
export interface LandHook
```

<a id="interface-LandedPush"></a>

**`LandedPush`** · `packages/agent-factory/src/task/land-hook.ts:50-53` · interface · ×0 files · ×0 uses

```ts
export interface LandedPush extends PushOutcome
```

What the push of a landing did.

<a id="interface-endedLandHooksOf"></a>

**`endedLandHooksOf`** · `packages/agent-factory/src/task/land-hook.ts:339-341` · function · ×0 files · ×0 uses

```ts
export async function endedLandHooksOf(origin: string): Promise<LandHookEnd[]>
```

The ended hooks `origin` declared.

<a id="interface-landHookEnv"></a>

**`landHookEnv`** · `packages/agent-factory/src/task/land-hook.ts:116-119` · function · ×0 files · ×0 uses

```ts
export function landHookEnv(hook: LandHook): Record<string, string>
```

The variables the hook's commands get on top of the caller's environment.
