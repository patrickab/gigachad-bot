# `packages/harness-bridge/src`

?

## Parent

- [`packages/harness-bridge/`](../harness-bridge.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`conformance/`](src/conformance.md)                | ? |
| [`pi/`](src/pi.md)                                  | ? |
| [`places/`](src/places.md)                          | ? |
| [`roles/`](src/roles.md)                            | ? |
| [`skills/`](src/skills.md)                          | Looks up the user's personal skills on disk, so a person can list them and call one by name. |
| [`tools/`](src/tools.md)                            | ? |
| [`contextBreakdown.ts`](src/contextBreakdown.ts.md) | Works out what fills an agent's context window: prompt, context files, tools, skills and conversation, in tokens. |
| [`contract.ts`](src/contract.ts.md)                 | Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions. |
| [`index.ts`](src/index.ts.md)                       | Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine. |
| [`values.ts`](src/values.ts.md)                     | Small shared helpers of harness-bridge: checking plain objects, lenient JSON parsing and paging through lists. |

## Entry points

- [`packages/harness-bridge/src/index.ts`](src/index.ts.md) — Main entry of the package: the engine contract with the role, place and skill API

## Imported by

- [`packages/agent-factory/src/task/`](../agent-factory/src/task.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](src/pi/client.ts.md#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:155-166` |

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
