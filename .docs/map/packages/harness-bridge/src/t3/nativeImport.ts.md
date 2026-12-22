# `packages/harness-bridge/src/t3/nativeImport.ts`

Native import on the t3 fork: one Pi session file becomes an idle `pi-bare` session continuing on a copy of it.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/nativeImport.ts:57` |
| [`ImportContext`](#interface-ImportContext) | type | ×0 | ×0 | What the engine hands the import: its project lookup, its definitions and its per-harness capabilities. | `packages/harness-bridge/src/t3/nativeImport.ts:89-93` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 | Only Pi session files are imported. | `packages/harness-bridge/src/t3/nativeImport.ts:59-62` |
| [`importNative`](#interface-importNative) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/nativeImport.ts:95-134` |
| [`resyncNative`](#interface-resyncNative) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/nativeImport.ts:136-162` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/nativeImport.ts:57` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-ImportContext"></a>

**`ImportContext`** · `packages/harness-bridge/src/t3/nativeImport.ts:89-93` · type · ×0 files · ×0 uses

```ts
export type ImportContext
```

What the engine hands the import: its project lookup, its definitions and its per-harness capabilities.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/nativeImport.ts:59-62` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

Only Pi session files are imported.

<a id="interface-importNative"></a>

**`importNative`** · `packages/harness-bridge/src/t3/nativeImport.ts:95-134` · function · ×0 files · ×0 uses

```ts
export async function importNative(wire: Wire, input: ImportInput, context: ImportContext): Promise<SessionSummary>
```

<a id="interface-resyncNative"></a>

**`resyncNative`** · `packages/harness-bridge/src/t3/nativeImport.ts:136-162` · function · ×0 files · ×0 uses

```ts
export async function resyncNative(
  wire: Wire,
  id: SessionId,
  capabilitiesOf: HarnessCapabilities,
): Promise<ResyncResult>
```
