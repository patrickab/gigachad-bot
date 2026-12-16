# `pi-host/src/json.ts`

True for a plain JSON object (not null, not an array).

## Directory

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/catalog/index.ts`](catalog/index.ts.md)
- [`pi-host/src/factory.ts`](factory.ts.md)
- [`pi-host/src/gateway/usage.ts`](gateway/usage.ts.md)
- [`pi-host/src/host/local/holders.ts`](host/local/holders.ts.md)
- [`pi-host/src/host/local/search.ts`](host/local/search.ts.md)
- [`pi-host/src/host/local/state.ts`](host/local/state.ts.md)
- [`pi-host/src/media.ts`](media.ts.md)
- [`pi-host/src/supervisor/host.ts`](supervisor/host.ts.md)
- [`pi-host/src/supervisor/resume.ts`](supervisor/resume.ts.md)
- [`pi-host/src/supervisor/session.ts`](supervisor/session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecord`](#interface-isRecord) | function | ×7 | ×24 | True for a plain JSON object (not null, not an array). | `pi-host/src/json.ts:2-4` |
| [`asRecord`](#interface-asRecord) | function | ×4 | ×10 | `value` when it is a plain JSON object, else an empty one. | `pi-host/src/json.ts:7-9` |

<a id="interface-isRecord"></a>

**`isRecord`** · `pi-host/src/json.ts:2-4` · function · ×7 files · ×24 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

True for a plain JSON object (not null, not an array).

<a id="interface-asRecord"></a>

**`asRecord`** · `pi-host/src/json.ts:7-9` · function · ×4 files · ×10 uses

```ts
export function asRecord(value: unknown): Record<string, unknown>
```

`value` when it is a plain JSON object, else an empty one.
