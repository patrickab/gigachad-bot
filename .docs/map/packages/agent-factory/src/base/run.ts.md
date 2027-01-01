# `packages/agent-factory/src/base/run.ts`

Runs the factory's external commands (gates, hooks, git) with timeouts, cancelling and a clean environment.

Every command gets a process group of its own, so a cancel or timeout ends everything it started that stays in that group. The file also decides which environment variables a command or runner may inherit: that keeps a gate that tests the factory itself from taking itself for a running task, and keeps the caller's secrets out of the factory's background runners.

Consumes:
- The process environment, among it the names a calling sandbox declares as its own
- harness-bridge's allow-list of environment variables (`handed-on-environment`), which filters what a runner inherits

Provides:
- A result for a command that ran, was killed or whose program or folder is missing; running one still rejects when the spawn itself throws, as for a too long argument list
- A runner whose running commands can all be cancelled at once, with a cleanup path that a cancel neither stops nor prevents
- One place to record timeouts that end a step
- A caller may name what to spawn in place of the command (`spawnAs`), which measured commands use to enter a control group
- The names of the variables that mark a booked command, which the core budget in `pool/` sets
- The environment under which git takes a landed branch for merged (`GIT_REPLACE_REF_BASE=refs/factory/landed/`), which every command gets
- The environment of a detached runner: only allow-listed variables, so no secret of whoever called the factory reaches what the runner starts
- The merge command with that environment, for texts that tell an agent or person to merge by hand

Invariants:
- A command started here does not inherit the runners' private variables or a sandbox's variables, nor does a runner through its inherited environment
- A command keeps the mark of the booked command it is started in, else it would wait for cores its parent holds; a detached runner loses it, because it outlives that command

State:
- Per process: where timeouts are recorded, by default nowhere

Facts:
- The allow-list filters only a runner's environment: a command run from a process that holds secrets inherits them
- A variable a gate, hook or runner needs that the allow-list does not hand on is missing in it
- Git run outside these commands, without the replace-ref variable, sees only the clean history of a landed target: landed branches read as unmerged there, and a merge can report conflicts the factory's merge has not
- The booking's variable names live here and not in the core budget, because this directory may not import `pool/`
- `pi.exec` is avoided because it reports a killed command as exit 0 and kills only the direct child
- Stdout is empty unless the caller asks for a number of characters; otherwise only the last 64,000 characters of mixed output are kept
- A command that leaves a daemon holding its pipes counts as ended one second after its exit
- Git's editors are set to `true`, because no command has a terminal

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/changed-exports.ts`](../agents/changed-exports.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](base-test-kit.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](../central-worktree/fork.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](../task/after-merge.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](../task/landing-commit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runCommand`](#interface-runCommand) | constant | ×62 | ×313 | Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`. | `packages/agent-factory/src/base/run.ts:207` |
| [`Exec`](#interface-Exec) | type | ×22 | ×110 |  | `packages/agent-factory/src/base/run.ts:102` |
| [`CommandResult`](#interface-CommandResult) | interface | ×7 | ×13 |  | `packages/agent-factory/src/base/run.ts:88-100` |
| [`timedOut`](#interface-timedOut) | function | ×7 | ×7 | Records that `what` ran into its limit `ms`; answers it as text for the step's error. | `packages/agent-factory/src/base/run.ts:116-119` |
| [`isSandboxCall`](#interface-isSandboxCall) | function | ×6 | ×8 | Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call. | `packages/agent-factory/src/base/run.ts:47-49` |
| [`CommandRunner`](#interface-CommandRunner) | class | ×4 | ×5 |  | `packages/agent-factory/src/base/run.ts:209-239` |
| [`LANDED_HISTORY_MERGE`](#interface-LANDED_HISTORY_MERGE) | constant | ×3 | ×4 | The merge to tell an agent or person to run: their shell has no `LANDED_HISTORY_ENV`, without which it reports… | `packages/agent-factory/src/base/run.ts:35` |
| [`recordTimeoutsIn`](#interface-recordTimeoutsIn) | function | ×3 | ×4 | Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner). | `packages/agent-factory/src/base/run.ts:107-109` |
| [`CommandOptions`](#interface-CommandOptions) | interface | ×2 | ×4 |  | `packages/agent-factory/src/base/run.ts:73-86` |
| [`runnerEnv`](#interface-runnerEnv) | function | ×2 | ×2 | The environment of a detached runner: what `handedOnEnvironment` lets through of the `inheritableEnv` of `env`, without… | `packages/agent-factory/src/base/run.ts:63-66` |
| [`LANDED_HISTORY_ENV`](#interface-LANDED_HISTORY_ENV) | constant | ×1 | ×1 | Git reads its replace refs here (contract landed-history): a landed commit has the landed branch's last commit as one… | `packages/agent-factory/src/base/run.ts:33` |
| [`SLOT_HELD_ENV`](#interface-SLOT_HELD_ENV) | constant | ×1 | ×2 |  | `packages/agent-factory/src/base/run.ts:41` |
| [`TEST_JOBS_ENV`](#interface-TEST_JOBS_ENV) | constant | ×1 | ×1 | Set in a booked command (`pool/core-budget.ts`): the cores it may use, and that what it runs books none of its own. | `packages/agent-factory/src/base/run.ts:40` |
| [`timeoutText`](#interface-timeoutText) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/run.ts:111-113` |
| [`SANDBOX_ENV`](#interface-SANDBOX_ENV) | constant | ×0 | ×0 | Set by a sandbox that calls the factory: the comma-separated names of the variables that are its own, maybe none. | `packages/agent-factory/src/base/run.ts:44` |
| [`commandEnv`](#interface-commandEnv) | function | ×0 | ×0 | The environment of a command: the `inheritableEnv` of `base`, plus `NO_EDITOR_ENV`, `LANDED_HISTORY_ENV` and `extra`. | `packages/agent-factory/src/base/run.ts:69-71` |
| [`inheritableEnv`](#interface-inheritableEnv) | function | ×0 | ×0 | `env` as a command or runner may inherit it: without `RUNNER_ONLY_ENV` and without a calling sandbox's variables. | `packages/agent-factory/src/base/run.ts:52-57` |

<a id="interface-runCommand"></a>

**`runCommand`** · `packages/agent-factory/src/base/run.ts:207` · constant · ×62 files · ×313 uses

```ts
export const runCommand: Exec
```

Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`.

<a id="interface-Exec"></a>

**`Exec`** · `packages/agent-factory/src/base/run.ts:102` · type · ×22 files · ×110 uses

```ts
export type Exec
```

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/agent-factory/src/base/run.ts:88-100` · interface · ×7 files · ×13 uses

```ts
export interface CommandResult
```

<a id="interface-timedOut"></a>

**`timedOut`** · `packages/agent-factory/src/base/run.ts:116-119` · function · ×7 files · ×7 uses

```ts
export function timedOut(what: string, ms: number): string
```

Records that `what` ran into its limit `ms`; answers it as text for the step's error.

<a id="interface-isSandboxCall"></a>

**`isSandboxCall`** · `packages/agent-factory/src/base/run.ts:47-49` · function · ×6 files · ×8 uses

```ts
export function isSandboxCall(): boolean
```

Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call.

<a id="interface-CommandRunner"></a>

**`CommandRunner`** · `packages/agent-factory/src/base/run.ts:209-239` · class · ×4 files · ×5 uses

```ts
export class CommandRunner
```

<a id="interface-LANDED_HISTORY_MERGE"></a>

**`LANDED_HISTORY_MERGE`** · `packages/agent-factory/src/base/run.ts:35` · constant · ×3 files · ×4 uses

```ts
export const LANDED_HISTORY_MERGE
```

The merge to tell an agent or person to run: their shell has no `LANDED_HISTORY_ENV`, without which it reports conflicts the factory's merge has not.

<a id="interface-recordTimeoutsIn"></a>

**`recordTimeoutsIn`** · `packages/agent-factory/src/base/run.ts:107-109` · function · ×3 files · ×4 uses

```ts
export function recordTimeoutsIn(record: (timeout: Timeout) => void): void
```

Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner).

<a id="interface-CommandOptions"></a>

**`CommandOptions`** · `packages/agent-factory/src/base/run.ts:73-86` · interface · ×2 files · ×4 uses

```ts
export interface CommandOptions
```

<a id="interface-runnerEnv"></a>

**`runnerEnv`** · `packages/agent-factory/src/base/run.ts:63-66` · function · ×2 files · ×2 uses

```ts
export function runnerEnv(env: Record<string, string | undefined>): Record<string, string | undefined>
```

The environment of a detached runner: what `handedOnEnvironment` lets through of the `inheritableEnv` of `env`, without
the booking it is started in, and with the user's agent dir (`withUserAgentDir`), as it outlives the session that starts it.

<a id="interface-LANDED_HISTORY_ENV"></a>

**`LANDED_HISTORY_ENV`** · `packages/agent-factory/src/base/run.ts:33` · constant · ×1 files · ×1 uses

```ts
export const LANDED_HISTORY_ENV
```

Git reads its replace refs here (contract landed-history): a landed commit has the landed branch's last commit as one
more parent, so ancestry, merge bases and ranges answer as after a merge commit. Git without it sees the clean history.

<a id="interface-SLOT_HELD_ENV"></a>

**`SLOT_HELD_ENV`** · `packages/agent-factory/src/base/run.ts:41` · constant · ×1 files · ×2 uses

```ts
export const SLOT_HELD_ENV
```

<a id="interface-TEST_JOBS_ENV"></a>

**`TEST_JOBS_ENV`** · `packages/agent-factory/src/base/run.ts:40` · constant · ×1 files · ×1 uses

```ts
export const TEST_JOBS_ENV
```

Set in a booked command (`pool/core-budget.ts`): the cores it may use, and that what it runs books none of its own.

<a id="interface-timeoutText"></a>

**`timeoutText`** · `packages/agent-factory/src/base/run.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function timeoutText({ what, ms }: Timeout): string
```

<a id="interface-SANDBOX_ENV"></a>

**`SANDBOX_ENV`** · `packages/agent-factory/src/base/run.ts:44` · constant · ×0 files · ×0 uses

```ts
export const SANDBOX_ENV
```

Set by a sandbox that calls the factory: the comma-separated names of the variables that are its own, maybe none.

<a id="interface-commandEnv"></a>

**`commandEnv`** · `packages/agent-factory/src/base/run.ts:69-71` · function · ×0 files · ×0 uses

```ts
export function commandEnv(base: Record<string, string | undefined>, extra: Record<string, string> = {}): Record<string, string | undefined>
```

The environment of a command: the `inheritableEnv` of `base`, plus `NO_EDITOR_ENV`, `LANDED_HISTORY_ENV` and `extra`.

<a id="interface-inheritableEnv"></a>

**`inheritableEnv`** · `packages/agent-factory/src/base/run.ts:52-57` · function · ×0 files · ×0 uses

```ts
export function inheritableEnv(env: Record<string, string | undefined>): Record<string, string | undefined>
```

`env` as a command or runner may inherit it: without `RUNNER_ONLY_ENV` and without a calling sandbox's variables.
