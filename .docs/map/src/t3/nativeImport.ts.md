# `src/t3/nativeImport.ts`

Native import on the t3 fork: one Pi session file becomes an idle `pi-bare` session continuing on a copy of it.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/nativeImport.ts:45` |
| [`ImportContext`](#interface-ImportContext) | type | ×0 | ×0 | What the engine hands the import: its project lookup, its definitions and its per-harness capabilities. | `src/t3/nativeImport.ts:69-73` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 | Only Pi session files are imported. | `src/t3/nativeImport.ts:47-50` |
| [`importNative`](#interface-importNative) | function | ×0 | ×0 |  | `src/t3/nativeImport.ts:75-114` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/nativeImport.ts:45` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-ImportContext"></a>

**`ImportContext`** · `src/t3/nativeImport.ts:69-73` · type · ×0 files · ×0 uses

```ts
export type ImportContext
```

What the engine hands the import: its project lookup, its definitions and its per-harness capabilities.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/nativeImport.ts:47-50` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

Only Pi session files are imported.

<a id="interface-importNative"></a>

**`importNative`** · `src/t3/nativeImport.ts:75-114` · function · ×0 files · ×0 uses

```ts
export async function importNative(wire: Wire, input: ImportInput, context: ImportContext): Promise<SessionSummary>
```
