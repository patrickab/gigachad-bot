# `packages/harness-bridge/src/t3/runHooks.ts`

Client-side run hooks (onRunEnd, onUsage, beforeTool) of one t3 Engine connection, driven by the fork's thread stream.

One follower per hooked session subscribes to the thread stream, folds runs and attempts, reports run ends and usage, and decides gated tool calls for the Pi and Claude harnesses. The Pi engine has its own counterpart in pi/runHooks.ts that implements the same contract by other means.

Consumes:
- t3 wire thread stream, run folds and result facts (threadRuns.ts, mapping.ts)
- piToolHooks.ts and claudeToolHooks.ts for each harness's approval requests
- turnControl.ts send/interrupt/cancel

Provides:
- RunHookRegistry, attachHooks, requireHookSupport, runtimeModeFor, isGatedThread
- ToolGate type, toolGateOf, gatedAgent, isToolGateInDefinition
- writesOf(WriteTarget, workspace) and the t3 capability declarations

Invariants:
- A throwing hook counts as its neutral answer (done, continue, deny); follow-up action failures are dropped
- Each approval request is decided once per follower

Facts:
- Private helpers oneLine, answerOrFallback, ignoringFailure, sendNextRun, deliverUsage coalescing loop and the RUN_END/USAGE/FAILED_HOOK constants have identical twins in pi/runHooks.ts
- ToolGate ({alsoTools:string[]}) is declared here and again in pi/launch.ts:68
- sendNextRun treats any EngineError code conflict as busy; the Pi twin tests conflict === running

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`packages/harness-bridge/src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/sessionSetup.ts`](sessionSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolGate`](#interface-ToolGate) | type | ×2 | ×4 | What gates a session's tool calls for its lifetime: the `alsoTools` of the `beforeTool` it was created with. | `packages/harness-bridge/src/t3/runHooks.ts:115` |
| [`WriteTarget`](#interface-WriteTarget) | type | ×2 | ×2 | What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries it,… | `packages/harness-bridge/src/t3/runHooks.ts:112` |
| [`gatedAgent`](#interface-gatedAgent) | function | ×1 | ×1 | `agent` as a session gated by `toolGate` loads it: with the harness's gate where its definition carries one. | `packages/harness-bridge/src/t3/runHooks.ts:141-144` |
| [`isGatedThread`](#interface-isGatedThread) | function | ×1 | ×1 | Whether the session of `thread` was created with `beforeTool`, read from the runtime mode the fork keeps for it. | `packages/harness-bridge/src/t3/runHooks.ts:147-149` |
| [`isToolGateInDefinition`](#interface-isToolGateInDefinition) | function | ×1 | ×1 | Whether a gated session's definition carries its gate; Claude's gate is its runtime mode alone (`runtimeModeFor`). | `packages/harness-bridge/src/t3/runHooks.ts:136-138` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/runHooks.ts:87` |
| [`RunHookRegistry`](#interface-RunHookRegistry) | class | ×0 | ×0 | The hooked sessions of one Engine connection. | `packages/harness-bridge/src/t3/runHooks.ts:171-204` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/runHooks.ts:88-90` |
| [`attachHooks`](#interface-attachHooks) | function | ×0 | ×0 | Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be. | `packages/harness-bridge/src/t3/runHooks.ts:157-168` |
| [`requireHookSupport`](#interface-requireHookSupport) | function | ×0 | ×0 | Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate. | `packages/harness-bridge/src/t3/runHooks.ts:118-127` |
| [`runtimeModeFor`](#interface-runtimeModeFor) | function | ×0 | ×0 | The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`. | `packages/harness-bridge/src/t3/runHooks.ts:152-154` |
| [`toolGateOf`](#interface-toolGateOf) | function | ×0 | ×0 | The tool gate a session created with `hooks` keeps for its lifetime; `undefined` without `beforeTool`. | `packages/harness-bridge/src/t3/runHooks.ts:130-133` |
| [`writesOf`](#interface-writesOf) | function | ×0 | ×0 | The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`. | `packages/harness-bridge/src/t3/runHooks.ts:503-511` |

<a id="interface-ToolGate"></a>

**`ToolGate`** · `packages/harness-bridge/src/t3/runHooks.ts:115` · type · ×2 files · ×4 uses

```ts
export type ToolGate
```

What gates a session's tool calls for its lifetime: the `alsoTools` of the `beforeTool` it was created with.

<a id="interface-WriteTarget"></a>

**`WriteTarget`** · `packages/harness-bridge/src/t3/runHooks.ts:112` · type · ×2 files · ×2 uses

```ts
export type WriteTarget
```

What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries
it, unchecked), or targets that cannot be derived.

<a id="interface-gatedAgent"></a>

**`gatedAgent`** · `packages/harness-bridge/src/t3/runHooks.ts:141-144` · function · ×1 files · ×1 uses

```ts
export function gatedAgent(agent: AgentDefinition, harness: HarnessId, toolGate: ToolGate | undefined): AgentDefinition
```

`agent` as a session gated by `toolGate` loads it: with the harness's gate where its definition carries one.

<a id="interface-isGatedThread"></a>

**`isGatedThread`** · `packages/harness-bridge/src/t3/runHooks.ts:147-149` · function · ×1 files · ×1 uses

```ts
export function isGatedThread(thread: T3Thread): boolean
```

Whether the session of `thread` was created with `beforeTool`, read from the runtime mode the fork keeps for it.

<a id="interface-isToolGateInDefinition"></a>

**`isToolGateInDefinition`** · `packages/harness-bridge/src/t3/runHooks.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function isToolGateInDefinition(harness: HarnessId): boolean
```

Whether a gated session's definition carries its gate; Claude's gate is its runtime mode alone (`runtimeModeFor`).

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/runHooks.ts:87` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-RunHookRegistry"></a>

**`RunHookRegistry`** · `packages/harness-bridge/src/t3/runHooks.ts:171-204` · class · ×0 files · ×0 uses

```ts
export class RunHookRegistry
```

The hooked sessions of one Engine connection.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/runHooks.ts:88-90` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-attachHooks"></a>

**`attachHooks`** · `packages/harness-bridge/src/t3/runHooks.ts:157-168` · function · ×0 files · ×0 uses

```ts
export async function attachHooks(wire: Wire, registry: RunHookRegistry, id: SessionId, hooks: RunHooks): Promise<void>
```

Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be.

<a id="interface-requireHookSupport"></a>

**`requireHookSupport`** · `packages/harness-bridge/src/t3/runHooks.ts:118-127` · function · ×0 files · ×0 uses

```ts
export function requireHookSupport(
  capabilitiesOf: HarnessCapabilities,
  harness: HarnessId,
  hooks: RunHooks | undefined,
): void
```

Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate.

<a id="interface-runtimeModeFor"></a>

**`runtimeModeFor`** · `packages/harness-bridge/src/t3/runHooks.ts:152-154` · function · ×0 files · ×0 uses

```ts
export function runtimeModeFor(hooks: RunHooks | undefined): string
```

The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`.

<a id="interface-toolGateOf"></a>

**`toolGateOf`** · `packages/harness-bridge/src/t3/runHooks.ts:130-133` · function · ×0 files · ×0 uses

```ts
export function toolGateOf(hooks: RunHooks | undefined): ToolGate | undefined
```

The tool gate a session created with `hooks` keeps for its lifetime; `undefined` without `beforeTool`.

<a id="interface-writesOf"></a>

**`writesOf`** · `packages/harness-bridge/src/t3/runHooks.ts:503-511` · function · ×0 files · ×0 uses

```ts
export function writesOf(target: WriteTarget, workspace: string | null): string[] | "unknown"
```

The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`.
