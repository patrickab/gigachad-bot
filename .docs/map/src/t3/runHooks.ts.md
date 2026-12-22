# `src/t3/runHooks.ts`

Run hooks (onRunEnd, onUsage, beforeTool) on the t3 fork, run client-side per Engine connection from the thread stream.

RunHookRegistry holds one SessionFollower per hooked session; gated sessions get runtime mode approval-required and their approval path is the harness's own (Pi: piToolHooks.ts, Claude: claudeToolHooks.ts). Shares its decision constants and helpers by copy with src/pi/runHooks.ts.

Consumes:
- t3 wire, thread runs, mapping, turn control, claudeToolHooks, piToolHooks

Provides:
- RunHookRegistry, attachHooks, requireHookSupport, toolGateOf, gatedAgent, isGatedThread, runtimeModeFor, writesOf, ToolGate, WriteTarget, CAPABILITIES

Invariants:
- a throwing hook counts as its neutral answer; a failing follow-up action is dropped
- `decide` is looked up at each request; a request waits while no connection has one registered

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`src/t3/sessionSetup.ts`](sessionSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolGate`](#interface-ToolGate) | type | ×2 | ×4 | What gates a session's tool calls for its lifetime: the `alsoTools` of the `beforeTool` it was created with. | `src/t3/runHooks.ts:115` |
| [`WriteTarget`](#interface-WriteTarget) | type | ×2 | ×2 | What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries it,… | `src/t3/runHooks.ts:112` |
| [`gatedAgent`](#interface-gatedAgent) | function | ×1 | ×1 | `agent` as a session gated by `toolGate` loads it: with the harness's gate where its definition carries one. | `src/t3/runHooks.ts:141-144` |
| [`isGatedThread`](#interface-isGatedThread) | function | ×1 | ×1 | Whether the session of `thread` was created with `beforeTool`, read from the runtime mode the fork keeps for it. | `src/t3/runHooks.ts:147-149` |
| [`isToolGateInDefinition`](#interface-isToolGateInDefinition) | function | ×1 | ×1 | Whether a gated session's definition carries its gate; Claude's gate is its runtime mode alone (`runtimeModeFor`). | `src/t3/runHooks.ts:136-138` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/runHooks.ts:87` |
| [`RunHookRegistry`](#interface-RunHookRegistry) | class | ×0 | ×0 | The hooked sessions of one Engine connection. | `src/t3/runHooks.ts:171-204` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/runHooks.ts:88-90` |
| [`attachHooks`](#interface-attachHooks) | function | ×0 | ×0 | Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be. | `src/t3/runHooks.ts:157-168` |
| [`requireHookSupport`](#interface-requireHookSupport) | function | ×0 | ×0 | Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate. | `src/t3/runHooks.ts:118-127` |
| [`runtimeModeFor`](#interface-runtimeModeFor) | function | ×0 | ×0 | The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`. | `src/t3/runHooks.ts:152-154` |
| [`toolGateOf`](#interface-toolGateOf) | function | ×0 | ×0 | The tool gate a session created with `hooks` keeps for its lifetime; `undefined` without `beforeTool`. | `src/t3/runHooks.ts:130-133` |
| [`writesOf`](#interface-writesOf) | function | ×0 | ×0 | The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`. | `src/t3/runHooks.ts:503-511` |

<a id="interface-ToolGate"></a>

**`ToolGate`** · `src/t3/runHooks.ts:115` · type · ×2 files · ×4 uses

```ts
export type ToolGate
```

What gates a session's tool calls for its lifetime: the `alsoTools` of the `beforeTool` it was created with.

<a id="interface-WriteTarget"></a>

**`WriteTarget`** · `src/t3/runHooks.ts:112` · type · ×2 files · ×2 uses

```ts
export type WriteTarget
```

What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries
it, unchecked), or targets that cannot be derived.

<a id="interface-gatedAgent"></a>

**`gatedAgent`** · `src/t3/runHooks.ts:141-144` · function · ×1 files · ×1 uses

```ts
export function gatedAgent(agent: AgentDefinition, harness: HarnessId, toolGate: ToolGate | undefined): AgentDefinition
```

`agent` as a session gated by `toolGate` loads it: with the harness's gate where its definition carries one.

<a id="interface-isGatedThread"></a>

**`isGatedThread`** · `src/t3/runHooks.ts:147-149` · function · ×1 files · ×1 uses

```ts
export function isGatedThread(thread: T3Thread): boolean
```

Whether the session of `thread` was created with `beforeTool`, read from the runtime mode the fork keeps for it.

<a id="interface-isToolGateInDefinition"></a>

**`isToolGateInDefinition`** · `src/t3/runHooks.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function isToolGateInDefinition(harness: HarnessId): boolean
```

Whether a gated session's definition carries its gate; Claude's gate is its runtime mode alone (`runtimeModeFor`).

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/runHooks.ts:87` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-RunHookRegistry"></a>

**`RunHookRegistry`** · `src/t3/runHooks.ts:171-204` · class · ×0 files · ×0 uses

```ts
export class RunHookRegistry
```

The hooked sessions of one Engine connection.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/runHooks.ts:88-90` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-attachHooks"></a>

**`attachHooks`** · `src/t3/runHooks.ts:157-168` · function · ×0 files · ×0 uses

```ts
export async function attachHooks(wire: Wire, registry: RunHookRegistry, id: SessionId, hooks: RunHooks): Promise<void>
```

Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be.

<a id="interface-requireHookSupport"></a>

**`requireHookSupport`** · `src/t3/runHooks.ts:118-127` · function · ×0 files · ×0 uses

```ts
export function requireHookSupport(
  capabilitiesOf: HarnessCapabilities,
  harness: HarnessId,
  hooks: RunHooks | undefined,
): void
```

Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate.

<a id="interface-runtimeModeFor"></a>

**`runtimeModeFor`** · `src/t3/runHooks.ts:152-154` · function · ×0 files · ×0 uses

```ts
export function runtimeModeFor(hooks: RunHooks | undefined): string
```

The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`.

<a id="interface-toolGateOf"></a>

**`toolGateOf`** · `src/t3/runHooks.ts:130-133` · function · ×0 files · ×0 uses

```ts
export function toolGateOf(hooks: RunHooks | undefined): ToolGate | undefined
```

The tool gate a session created with `hooks` keeps for its lifetime; `undefined` without `beforeTool`.

<a id="interface-writesOf"></a>

**`writesOf`** · `src/t3/runHooks.ts:503-511` · function · ×0 files · ×0 uses

```ts
export function writesOf(target: WriteTarget, workspace: string | null): string[] | "unknown"
```

The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`.
