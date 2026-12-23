# `packages/harness-bridge`

?

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`docs/`](harness-bridge/docs.md)                  | ? |
| [`src/`](harness-bridge/src.md)                    | ? |
| [`.gitignore`](harness-bridge/.gitignore.md)       | ? |
| [`AGENTS.md`](harness-bridge/AGENTS.md.md)         | ? |
| [`README.md`](harness-bridge/README.md.md)         | ? |
| [`package.json`](harness-bridge/package.json.md)   | Manifest of the harness-bridge workspace package and its entry exports. |
| [`tsconfig.json`](harness-bridge/tsconfig.json.md) | ? |

## Imported by

- [`packages/agent-factory/src/task/`](agent-factory/src/task.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](harness-bridge/src/pi/client.ts.md#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:153-164` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:153-164` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
