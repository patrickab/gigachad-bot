# `pi-host/src/memory`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`routes.ts`](memory/routes.ts.md) | The Memory window's routes (contract user-memory-wiring, "pi-host Memory routes"): a thin translation of HTTP to… |

## Imports from

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleMemory`](memory/routes.ts.md#interface-handleMemory) | function | ×1 | ×1 | The answer to a `/memory/*` request, `undefined` for any other path. | `pi-host/src/memory/routes.ts:54-64` |

**`handleMemory`** · `pi-host/src/memory/routes.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function handleMemory(request: Request, url: URL, options: UserMemoryOptions = {}): Promise<Response | undefined>
```

The answer to a `/memory/*` request, `undefined` for any other path.
