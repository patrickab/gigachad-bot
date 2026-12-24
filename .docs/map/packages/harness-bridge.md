# `packages/harness-bridge`

?

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`docs/`](harness-bridge/docs.md)                  | ? |
| [`src/`](harness-bridge/src.md)                    | ? |
| [`.gitignore`](harness-bridge/.gitignore.md)       | Keeps the installed dependencies of the harness-bridge package out of git. |
| [`AGENTS.md`](harness-bridge/AGENTS.md.md)         | Rules for coding agents that change harness-bridge, the layer between the apps and the agent engine. |
| [`README.md`](harness-bridge/README.md.md)         | Manual of harness-bridge: how apps run agents through it, configure roles and places, and serve tools to agents. |
| [`package.json`](harness-bridge/package.json.md)   | Package manifest of harness-bridge: its four public entries, check scripts and dependencies. |
| [`tsconfig.json`](harness-bridge/tsconfig.json.md) | TypeScript settings for type-checking harness-bridge's source and tests. |

## Imported by

- [`packages/agent-factory/src/task/`](agent-factory/src/task.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](harness-bridge/src/pi/client.ts.md#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:155-166` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
