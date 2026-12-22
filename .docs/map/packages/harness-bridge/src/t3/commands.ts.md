# `packages/harness-bridge/src/t3/commands.ts`

A t3 session's harness commands: listing them and running one (`commands`, `runCommand`, capability `commands`).

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/commands.ts:19` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/commands.ts:20-23` |
| [`commands`](#interface-commands) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/commands.ts:32-35` |
| [`runCommand`](#interface-runCommand) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/commands.ts:37-49` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/commands.ts:19` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/commands.ts:20-23` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-commands"></a>

**`commands`** · `packages/harness-bridge/src/t3/commands.ts:32-35` · function · ×0 files · ×0 uses

```ts
export async function commands(wire: Wire, capabilitiesOf: HarnessCapabilities, id: SessionId): Promise<HarnessCommand[]>
```

<a id="interface-runCommand"></a>

**`runCommand`** · `packages/harness-bridge/src/t3/commands.ts:37-49` · function · ×0 files · ×0 uses

```ts
export async function runCommand(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: { name: string; args?: string },
): Promise<TurnId>
```
