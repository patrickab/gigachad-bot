# `packages/harness-bridge/src/pi/launch.ts`

Describes how to start the Pi process of one session: command, argv, environment and working directory.

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](definition.ts.md)
- [`packages/harness-bridge/src/pi/toolHookExtension.ts`](toolHookExtension.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/piProcess.ts`](piProcess.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](service/models.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolGate`](#interface-ToolGate) | type | ×4 | ×6 | How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it. | `packages/harness-bridge/src/pi/launch.ts:68` |
| [`PiLaunch`](#interface-PiLaunch) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/launch.ts:70` |
| [`buildPiLaunch`](#interface-buildPiLaunch) | function | ×1 | ×1 | The launch of the session's Pi process; with a setup it first rebuilds the session's launch files. | `packages/harness-bridge/src/pi/launch.ts:82-99` |
| [`definedValues`](#interface-definedValues) | function | ×1 | ×1 | The environment without its unset variables, as a Pi process takes it. | `packages/harness-bridge/src/pi/launch.ts:154-157` |
| [`sessionLaunchPaths`](#interface-sessionLaunchPaths) | function | ×1 | ×1 | Where a session with a setup keeps its launch files below `stateDir`. | `packages/harness-bridge/src/pi/launch.ts:73-79` |
| [`PiLaunchInput`](#interface-PiLaunchInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/launch.ts:43-65` |

<a id="interface-ToolGate"></a>

**`ToolGate`** · `packages/harness-bridge/src/pi/launch.ts:68` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it.

<a id="interface-PiLaunch"></a>

**`PiLaunch`** · `packages/harness-bridge/src/pi/launch.ts:70` · type · ×1 files · ×2 uses

```ts
export type PiLaunch
```

<a id="interface-buildPiLaunch"></a>

**`buildPiLaunch`** · `packages/harness-bridge/src/pi/launch.ts:82-99` · function · ×1 files · ×1 uses

```ts
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch>
```

The launch of the session's Pi process; with a setup it first rebuilds the session's launch files.

<a id="interface-definedValues"></a>

**`definedValues`** · `packages/harness-bridge/src/pi/launch.ts:154-157` · function · ×1 files · ×1 uses

```ts
export function definedValues(environment: Record<string, string | undefined>): Record<string, string>
```

The environment without its unset variables, as a Pi process takes it.

<a id="interface-sessionLaunchPaths"></a>

**`sessionLaunchPaths`** · `packages/harness-bridge/src/pi/launch.ts:73-79` · function · ×1 files · ×1 uses

```ts
export function sessionLaunchPaths(stateDir: string, sessionId: SessionId): { agentDir: string; systemPromptFile: string }
```

Where a session with a setup keeps its launch files below `stateDir`.

<a id="interface-PiLaunchInput"></a>

**`PiLaunchInput`** · `packages/harness-bridge/src/pi/launch.ts:43-65` · type · ×0 files · ×0 uses

```ts
export type PiLaunchInput
```
