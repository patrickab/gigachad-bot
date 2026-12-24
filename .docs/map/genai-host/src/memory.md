# `genai-host/src/memory`

?

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`routes.ts`](memory/routes.ts.md) | The Memory window's routes (contract user-memory-wiring, "genai-host Memory routes"): a thin translation of HTTP to… |

## Imports from

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleMemory`](memory/routes.ts.md#interface-handleMemory) | function | ×1 | ×1 | The answer to a `/memory/*` request, `undefined` for any other path. | `genai-host/src/memory/routes.ts:54-64` |

**`handleMemory`** · `genai-host/src/memory/routes.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function handleMemory(request: Request, url: URL, options: UserMemoryOptions = {}): Promise<Response | undefined>
```

The answer to a `/memory/*` request, `undefined` for any other path.
