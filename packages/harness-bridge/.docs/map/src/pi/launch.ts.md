# `src/pi/launch.ts`

Builds the command, argv, environment and cwd of one session's Pi process, rebuilding its launch files.

Extensions come from the definition (its own, `builtin:mcp` with MCP servers, `builtin:codemode` with extras.codemode), then the caller's list (`--extension`), then the tool hook extension when the session is gated; the environment is the service's process.env unless given. With a setup it rebuilds `<stateDir>/launch/<id>/` (agent dir via agentDir.ts) at every call.

Consumes:
- definition.ts resolvePiDefinition
- agentDir.ts buildSessionAgentDir
- toolHookExtension.ts ALSO_TOOLS_VARIABLE (and the file's own path)

Provides:
- buildPiLaunch, sessionLaunchPaths
- ToolGate: a gated session's alsoTools
- definedValues: an environment without its unset variables, also used by service/models.ts for its Pi process

Invariants:
- call only while no Pi process of the session runs
- never passes --session-dir
- the tool hook extension is loaded exactly when toolGate is given, its alsoTools as JSON in HARNESS_BRIDGE_ALSO_TOOLS
- codemode on: `+codemode` joins the one `--tools` list after the built-ins and `--no-tools` is never used; off: neither builtin:codemode nor +codemode appears

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/agentDir.ts`](agentDir.ts.md)
- [`src/pi/definition.ts`](definition.ts.md)
- [`src/pi/toolHookExtension.ts`](toolHookExtension.ts.md)

## Imported by

- [`src/pi/piProcess.ts`](piProcess.ts.md)
- [`src/pi/runHooks.ts`](runHooks.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`src/pi/service/models.ts`](service/models.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolGate`](#interface-ToolGate) | type | ×4 | ×6 | How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it. | `src/pi/launch.ts:68` |
| [`PiLaunch`](#interface-PiLaunch) | type | ×1 | ×2 |  | `src/pi/launch.ts:70` |
| [`buildPiLaunch`](#interface-buildPiLaunch) | function | ×1 | ×1 | The launch of the session's Pi process; with a setup it first rebuilds the session's launch files. | `src/pi/launch.ts:82-99` |
| [`definedValues`](#interface-definedValues) | function | ×1 | ×1 | The environment without its unset variables, as a Pi process takes it. | `src/pi/launch.ts:154-157` |
| [`sessionLaunchPaths`](#interface-sessionLaunchPaths) | function | ×1 | ×1 | Where a session with a setup keeps its launch files below `stateDir`. | `src/pi/launch.ts:73-79` |
| [`PiLaunchInput`](#interface-PiLaunchInput) | type | ×0 | ×0 |  | `src/pi/launch.ts:43-65` |

<a id="interface-ToolGate"></a>

**`ToolGate`** · `src/pi/launch.ts:68` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

How a session created with `beforeTool` is gated: `alsoTools` as `RunHooks.beforeTool` gave it.

<a id="interface-PiLaunch"></a>

**`PiLaunch`** · `src/pi/launch.ts:70` · type · ×1 files · ×2 uses

```ts
export type PiLaunch
```

<a id="interface-buildPiLaunch"></a>

**`buildPiLaunch`** · `src/pi/launch.ts:82-99` · function · ×1 files · ×1 uses

```ts
export async function buildPiLaunch(input: PiLaunchInput): Promise<PiLaunch>
```

The launch of the session's Pi process; with a setup it first rebuilds the session's launch files.

<a id="interface-definedValues"></a>

**`definedValues`** · `src/pi/launch.ts:154-157` · function · ×1 files · ×1 uses

```ts
export function definedValues(environment: Record<string, string | undefined>): Record<string, string>
```

The environment without its unset variables, as a Pi process takes it.

<a id="interface-sessionLaunchPaths"></a>

**`sessionLaunchPaths`** · `src/pi/launch.ts:73-79` · function · ×1 files · ×1 uses

```ts
export function sessionLaunchPaths(stateDir: string, sessionId: SessionId): { agentDir: string; systemPromptFile: string }
```

Where a session with a setup keeps its launch files below `stateDir`.

<a id="interface-PiLaunchInput"></a>

**`PiLaunchInput`** · `src/pi/launch.ts:43-65` · type · ×0 files · ×0 uses

```ts
export type PiLaunchInput
```
