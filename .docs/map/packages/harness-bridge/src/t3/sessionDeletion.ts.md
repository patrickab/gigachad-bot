# `packages/harness-bridge/src/t3/sessionDeletion.ts`

Deleting a t3 session (`deleteSession`, capability `delete`): the fork's harness-neutral `thread.delete`.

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
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionDeletion.ts:16` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionDeletion.ts:17` |
| [`deleteSession`](#interface-deleteSession) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionDeletion.ts:19-24` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/sessionDeletion.ts:16` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/sessionDeletion.ts:17` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-deleteSession"></a>

**`deleteSession`** · `packages/harness-bridge/src/t3/sessionDeletion.ts:19-24` · function · ×0 files · ×0 uses

```ts
export async function deleteSession(wire: Wire, capabilitiesOf: HarnessCapabilities, id: SessionId): Promise<void>
```
