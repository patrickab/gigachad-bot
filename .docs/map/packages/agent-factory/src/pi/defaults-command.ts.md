# `packages/agent-factory/src/pi/defaults-command.ts`

The /factory-defaults command: shows a repository's model tiers and roles and where each setting comes from

Each repository can override which model a tier uses and which tier a role runs on. The command lets a user see the values in effect and whether each comes from the repository or from the factory's defaults.

Consumes:
- The factory's registered repositories and the repository's settings, both through the CLI child

Provides:
- A read-only listing shown as a notification; failures are notified too, never thrown

Facts:
- It changes nothing: settings change only by a commit to `factory.yaml` on the default branch, so an edit in the working tree does not show
- In a directory outside a registered repository it only warns

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`defaultsCommand`](#interface-defaultsCommand) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/defaults-command.ts:12-32` |

<a id="interface-defaultsCommand"></a>

**`defaultsCommand`** · `packages/agent-factory/src/pi/defaults-command.ts:12-32` · function · ×1 files · ×1 uses

```ts
export async function defaultsCommand(ctx: ExtensionCommandContext): Promise<void>
```
