# `packages/agent-factory/src/wave/stand-in-runners-test-kit.ts`

Stand-ins of the detached wave and task runners, for tests of what a start records or which release it runs from, not…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`installStandInRunners`](#interface-installStandInRunners) | function | ×0 | ×0 | From now on the `runners` this process starts are stand-ins, the others the real ones (`[]`: all real). | `packages/agent-factory/src/wave/stand-in-runners-test-kit.ts:39-64` |

<a id="interface-installStandInRunners"></a>

**`installStandInRunners`** · `packages/agent-factory/src/wave/stand-in-runners-test-kit.ts:39-64` · function · ×0 files · ×0 uses

```ts
export function installStandInRunners(runners: StandInRunner[] = ["wave", "task"]): void
```

From now on the `runners` this process starts are stand-ins, the others the real ones (`[]`: all real).
