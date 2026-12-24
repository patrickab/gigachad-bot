# `packages/agent-factory/src/base/run.ts`

Runs the factory's external commands (gates, hooks, git) with timeouts, cancelling and a clean environment.

Every command gets a process group of its own, so a cancel or timeout ends everything it started that stays in that group. The file also decides which environment variables a command or runner may inherit, which keeps a gate that tests the factory itself from taking itself for a running task.

Consumes:
- The process environment, among it the names a calling sandbox declares as its own

Provides:
- A result for a command that ran, was killed or whose program or folder is missing; running one still rejects when the spawn itself throws, as for a too long argument list
- A runner whose running commands can all be cancelled at once, with a cleanup path that a cancel neither stops nor prevents
- One place to record timeouts that end a step
- A caller may name what to spawn in place of the command (`spawnAs`), which measured commands use to enter a control group

Invariants:
- A command started here does not inherit the runners' private variables or a sandbox's variables, nor does a runner through its inherited environment
- Exit code null means killed by a signal or not started: callers check it together with `killed`
- `spawnAs` is called only when a process is really started, and what it names must exec the command, else signals miss it

State:
- Per process: where timeouts are recorded, by default nowhere

Facts:
- `pi.exec` is avoided because it reports a killed command as exit 0 and kills only the direct child
- Stdout is empty unless the caller asks for a number of characters; otherwise only the last 64,000 characters of mixed output are kept
- A command that leaves a daemon holding its pipes counts as ended one second after its exit
- Git's editors are set to `true`, because no command has a terminal

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](../pi/thread-supervisors.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](../workspace/sync-dependents.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runCommand`](#interface-runCommand) | constant | ×52 | ×242 | Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`. | `packages/agent-factory/src/base/run.ts:175` |
| [`Exec`](#interface-Exec) | type | ×14 | ×83 |  | `packages/agent-factory/src/base/run.ts:71` |
| [`CommandResult`](#interface-CommandResult) | interface | ×8 | ×19 |  | `packages/agent-factory/src/base/run.ts:55-69` |
| [`CommandRunner`](#interface-CommandRunner) | class | ×3 | ×4 |  | `packages/agent-factory/src/base/run.ts:177-207` |
| [`recordTimeoutsIn`](#interface-recordTimeoutsIn) | function | ×3 | ×4 | Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner). | `packages/agent-factory/src/base/run.ts:76-78` |
| [`inheritableEnv`](#interface-inheritableEnv) | function | ×2 | ×2 | `env` as a command or runner may inherit it: without `RUNNER_ONLY_ENV` and without a calling sandbox's variables. | `packages/agent-factory/src/base/run.ts:32-37` |
| [`isSandboxCall`](#interface-isSandboxCall) | function | ×2 | ×2 | Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call. | `packages/agent-factory/src/base/run.ts:27-29` |
| [`timedOut`](#interface-timedOut) | function | ×2 | ×3 | Records that `what` ran into its limit `ms`; answers it as text for the step's error. | `packages/agent-factory/src/base/run.ts:85-88` |
| [`CommandOptions`](#interface-CommandOptions) | interface | ×1 | ×3 |  | `packages/agent-factory/src/base/run.ts:44-53` |
| [`timeoutText`](#interface-timeoutText) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/run.ts:80-82` |
| [`SANDBOX_ENV`](#interface-SANDBOX_ENV) | constant | ×0 | ×0 | Set by a sandbox that calls the factory: the comma-separated names of the variables that are its own, maybe none. | `packages/agent-factory/src/base/run.ts:24` |
| [`commandEnv`](#interface-commandEnv) | function | ×0 | ×0 | The environment of a command: the `inheritableEnv` of `base`, plus `NO_EDITOR_ENV` and `extra`. | `packages/agent-factory/src/base/run.ts:40-42` |

<a id="interface-runCommand"></a>

**`runCommand`** · `packages/agent-factory/src/base/run.ts:175` · constant · ×52 files · ×242 uses

```ts
export const runCommand: Exec
```

Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`.

<a id="interface-Exec"></a>

**`Exec`** · `packages/agent-factory/src/base/run.ts:71` · type · ×14 files · ×83 uses

```ts
export type Exec
```

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/agent-factory/src/base/run.ts:55-69` · interface · ×8 files · ×19 uses

```ts
export interface CommandResult
```

<a id="interface-CommandRunner"></a>

**`CommandRunner`** · `packages/agent-factory/src/base/run.ts:177-207` · class · ×3 files · ×4 uses

```ts
export class CommandRunner
```

<a id="interface-recordTimeoutsIn"></a>

**`recordTimeoutsIn`** · `packages/agent-factory/src/base/run.ts:76-78` · function · ×3 files · ×4 uses

```ts
export function recordTimeoutsIn(record: (timeout: Timeout) => void): void
```

Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner).

<a id="interface-inheritableEnv"></a>

**`inheritableEnv`** · `packages/agent-factory/src/base/run.ts:32-37` · function · ×2 files · ×2 uses

```ts
export function inheritableEnv(env: Record<string, string | undefined>): Record<string, string | undefined>
```

`env` as a command or runner may inherit it: without `RUNNER_ONLY_ENV` and without a calling sandbox's variables.

<a id="interface-isSandboxCall"></a>

**`isSandboxCall`** · `packages/agent-factory/src/base/run.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function isSandboxCall(): boolean
```

Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call.

<a id="interface-timedOut"></a>

**`timedOut`** · `packages/agent-factory/src/base/run.ts:85-88` · function · ×2 files · ×3 uses

```ts
export function timedOut(what: string, ms: number): string
```

Records that `what` ran into its limit `ms`; answers it as text for the step's error.

<a id="interface-CommandOptions"></a>

**`CommandOptions`** · `packages/agent-factory/src/base/run.ts:44-53` · interface · ×1 files · ×3 uses

```ts
export interface CommandOptions
```

<a id="interface-timeoutText"></a>

**`timeoutText`** · `packages/agent-factory/src/base/run.ts:80-82` · function · ×1 files · ×1 uses

```ts
export function timeoutText({ what, ms }: Timeout): string
```

<a id="interface-SANDBOX_ENV"></a>

**`SANDBOX_ENV`** · `packages/agent-factory/src/base/run.ts:24` · constant · ×0 files · ×0 uses

```ts
export const SANDBOX_ENV
```

Set by a sandbox that calls the factory: the comma-separated names of the variables that are its own, maybe none.

<a id="interface-commandEnv"></a>

**`commandEnv`** · `packages/agent-factory/src/base/run.ts:40-42` · function · ×0 files · ×0 uses

```ts
export function commandEnv(base: Record<string, string | undefined>, extra: Record<string, string> = {}): Record<string, string | undefined>
```

The environment of a command: the `inheritableEnv` of `base`, plus `NO_EDITOR_ENV` and `extra`.
