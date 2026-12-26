# `packages/agent-factory/src/base/release-call.ts`

Runs a factory action in a fresh process with the code of a chosen factory release

A long-running session keeps the release of the factory it was started with, while newer ones are published. Work that starts something new is handed through this file to the current release, a retry of a wave's task to the release its live wave runner runs, and the Pi extension calls its own release's command line the same way.

Consumes:
- The command line of the target release, called as `<action> - <mode>` with its parameters as JSON on stdin
- `bun` on PATH

Provides:
- The result of an action done in another release, with that release's error code, message and detail thrown as if local
- A direct call without a child process when the target release is the running code

Invariants:
- The `--call` form, its parameters and its answer must stay readable for older releases, as releases of different ages call each other

Facts:
- Parameters go in as a blob, not a pipe, so a child that dies early fails with its own error and not with EPIPE
- The child's session id is set to the caller's, or cleared: else it would take the one this process inherited
- A child that prints a JSON object counts as answered whatever its exit code
- An abort sends SIGINT to the child
- Errors name the release by its commit instead of its path, since paths are scrubbed from an agent's text

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-planner.ts`](../actions/actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/pi/cli-test-kit.ts`](../pi/cli-test-kit.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startInRelease`](#interface-startInRelease) | function | ×7 | ×10 | Does the work of the starting `action` in the release at `root`: `startHere` when that is the running code, else that… | `packages/agent-factory/src/base/release-call.ts:67-72` |
| [`CLI_ENTRY`](#interface-CLI_ENTRY) | constant | ×2 | ×2 | The entry of the CLI below a factory root. | `packages/agent-factory/src/base/release-call.ts:15` |
| [`callCli`](#interface-callCli) | function | ×1 | ×1 | Runs one core action in the CLI at `root` (`--call`: no role check, no view); throws the core's `FactoryError`. | `packages/agent-factory/src/base/release-call.ts:57-61` |
| [`runCliChild`](#interface-runCliChild) | function | ×1 | ×2 | Runs `&lt;action> - &lt;mode>` of the CLI at `root` with `params` on stdin and answers the JSON object it prints; a CLI that… | `packages/agent-factory/src/base/release-call.ts:29-52` |

<a id="interface-startInRelease"></a>

**`startInRelease`** · `packages/agent-factory/src/base/release-call.ts:67-72` · function · ×7 files · ×10 uses

```ts
export async function startInRelease<Result>(root: string, action: string, params: Record<string, unknown>, caller: StartCaller, startHere: () => Promise<Result>): Promise<Result>
```

Does the work of the starting `action` in the release at `root`: `startHere` when that is the running code, else that release's CLI.

<a id="interface-CLI_ENTRY"></a>

**`CLI_ENTRY`** · `packages/agent-factory/src/base/release-call.ts:15` · constant · ×2 files · ×2 uses

```ts
export const CLI_ENTRY
```

The entry of the CLI below a factory root.

<a id="interface-callCli"></a>

**`callCli`** · `packages/agent-factory/src/base/release-call.ts:57-61` · function · ×1 files · ×1 uses

```ts
export async function callCli<Result>(root: string, action: string, params: Record<string, unknown>, child: CliChild): Promise<Result>
```

Runs one core action in the CLI at `root` (`--call`: no role check, no view); throws the core's `FactoryError`.

<a id="interface-runCliChild"></a>

**`runCliChild`** · `packages/agent-factory/src/base/release-call.ts:29-52` · function · ×1 files · ×2 uses

```ts
export async function runCliChild(root: string, action: string, mode: "--tool" | "--call" | "--view", params: Record<string, unknown>, child: CliChild): Promise<object>
```

Runs `<action> - <mode>` of the CLI at `root` with `params` on stdin and answers the JSON object it prints; a CLI
that cannot run or prints none is `failed`, naming its release and the cause. An abort sends SIGINT.
