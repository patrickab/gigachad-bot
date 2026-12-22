# `pi-host/src/json.ts`

True for a plain JSON object (not null, not an array).

## Directory

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`pi-host/src/engine/forkDefinition.ts`](engine/forkDefinition.ts.md)
- [`pi-host/src/engine/index.ts`](engine/index.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](engine/roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](engine/threadSetup.ts.md)
- [`pi-host/src/gateway/usage.ts`](gateway/usage.ts.md)
- [`pi-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`pi-host/src/tools/backend.ts`](tools/backend.ts.md)
- [`pi-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecord`](#interface-isRecord) | function | ×7 | ×23 | True for a plain JSON object (not null, not an array). | `pi-host/src/json.ts:2-4` |
| [`asRecord`](#interface-asRecord) | function | ×2 | ×13 | `value` when it is a plain JSON object, else an empty one. | `pi-host/src/json.ts:7-9` |

<a id="interface-isRecord"></a>

**`isRecord`** · `pi-host/src/json.ts:2-4` · function · ×7 files · ×23 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

True for a plain JSON object (not null, not an array).

<a id="interface-asRecord"></a>

**`asRecord`** · `pi-host/src/json.ts:7-9` · function · ×2 files · ×13 uses

```ts
export function asRecord(value: unknown): Record<string, unknown>
```

`value` when it is a plain JSON object, else an empty one.
