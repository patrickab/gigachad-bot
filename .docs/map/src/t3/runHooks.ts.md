# `src/t3/runHooks.ts`

Run hooks on the t3 fork (`createSession`'s `hooks`, `attachHooks`): callbacks run client-side by one Engine connection.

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

- [`src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/piToolHooks.ts`](piToolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WriteTarget`](#interface-WriteTarget) | type | ×2 | ×2 | What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries it,… | `src/t3/runHooks.ts:109` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/runHooks.ts:84` |
| [`RunHookRegistry`](#interface-RunHookRegistry) | class | ×0 | ×0 | The hooked sessions of one Engine connection. | `src/t3/runHooks.ts:151-184` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/runHooks.ts:85-87` |
| [`attachHooks`](#interface-attachHooks) | function | ×0 | ×0 | Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be. | `src/t3/runHooks.ts:137-148` |
| [`gatedAgent`](#interface-gatedAgent) | function | ×0 | ×0 | `agent` as a session created with `hooks` loads it: with the harness's gate when they hold `beforeTool`. | `src/t3/runHooks.ts:124-129` |
| [`requireHookSupport`](#interface-requireHookSupport) | function | ×0 | ×0 | Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate. | `src/t3/runHooks.ts:112-121` |
| [`runtimeModeFor`](#interface-runtimeModeFor) | function | ×0 | ×0 | The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`. | `src/t3/runHooks.ts:132-134` |
| [`writesOf`](#interface-writesOf) | function | ×0 | ×0 | The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`. | `src/t3/runHooks.ts:483-491` |

<a id="interface-WriteTarget"></a>

**`WriteTarget`** · `src/t3/runHooks.ts:109` · type · ×2 files · ×2 uses

```ts
export type WriteTarget
```

What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries
it, unchecked), or targets that cannot be derived.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/runHooks.ts:84` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-RunHookRegistry"></a>

**`RunHookRegistry`** · `src/t3/runHooks.ts:151-184` · class · ×0 files · ×0 uses

```ts
export class RunHookRegistry
```

The hooked sessions of one Engine connection.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/runHooks.ts:85-87` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-attachHooks"></a>

**`attachHooks`** · `src/t3/runHooks.ts:137-148` · function · ×0 files · ×0 uses

```ts
export async function attachHooks(wire: Wire, registry: RunHookRegistry, id: SessionId, hooks: RunHooks): Promise<void>
```

Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be.

<a id="interface-gatedAgent"></a>

**`gatedAgent`** · `src/t3/runHooks.ts:124-129` · function · ×0 files · ×0 uses

```ts
export function gatedAgent(agent: AgentDefinition, harness: HarnessId, hooks: RunHooks | undefined): AgentDefinition
```

`agent` as a session created with `hooks` loads it: with the harness's gate when they hold `beforeTool`.

<a id="interface-requireHookSupport"></a>

**`requireHookSupport`** · `src/t3/runHooks.ts:112-121` · function · ×0 files · ×0 uses

```ts
export function requireHookSupport(
  capabilitiesOf: HarnessCapabilities,
  harness: HarnessId,
  hooks: RunHooks | undefined,
): void
```

Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate.

<a id="interface-runtimeModeFor"></a>

**`runtimeModeFor`** · `src/t3/runHooks.ts:132-134` · function · ×0 files · ×0 uses

```ts
export function runtimeModeFor(hooks: RunHooks | undefined): string
```

The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`.

<a id="interface-writesOf"></a>

**`writesOf`** · `src/t3/runHooks.ts:483-491` · function · ×0 files · ×0 uses

```ts
export function writesOf(target: WriteTarget, workspace: string | null): string[] | "unknown"
```

The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`.
