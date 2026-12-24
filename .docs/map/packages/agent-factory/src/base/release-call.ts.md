# `packages/agent-factory/src/base/release-call.ts`

The one step into the CLI of a factory root (contract release-starts): a fresh process with that root's code.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/release-users.ts`](release-users.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/pi/cli-test-kit.ts`](../pi/cli-test-kit.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startInRelease`](#interface-startInRelease) | function | ×5 | ×7 | Does the work of the starting `action` in the release at `root`: `startHere` when that is the running code, else that… | `packages/agent-factory/src/base/release-call.ts:67-72` |
| [`CLI_ENTRY`](#interface-CLI_ENTRY) | constant | ×2 | ×2 | The entry of the CLI below a factory root. | `packages/agent-factory/src/base/release-call.ts:15` |
| [`callCli`](#interface-callCli) | function | ×1 | ×1 | Runs one core action in the CLI at `root` (`--call`: no role check, no view); throws the core's `FactoryError`. | `packages/agent-factory/src/base/release-call.ts:57-61` |
| [`runCliChild`](#interface-runCliChild) | function | ×1 | ×2 | Runs `&lt;action> - &lt;mode>` of the CLI at `root` with `params` on stdin and answers the JSON object it prints; a CLI that… | `packages/agent-factory/src/base/release-call.ts:29-52` |

<a id="interface-startInRelease"></a>

**`startInRelease`** · `packages/agent-factory/src/base/release-call.ts:67-72` · function · ×5 files · ×7 uses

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
