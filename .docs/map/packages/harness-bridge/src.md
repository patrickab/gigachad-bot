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
| [`skills/`](src/skills.md)                          | ? |
| [`tools/`](src/tools.md)                            | ? |
| [`contextBreakdown.ts`](src/contextBreakdown.ts.md) | Pure mapping of a session's used tokens onto the parts of a context breakdown for the Pi engine. |
| [`contract.ts`](src/contract.ts.md)                 | The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError. |
| [`index.ts`](src/index.ts.md)                       | harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine. This entry (`harness-bridge`)… |
| [`values.ts`](src/values.ts.md)                     | Small value helpers the package shares: the plain-object test, lenient JSON parsing, offset-cursor paging and the… |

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
