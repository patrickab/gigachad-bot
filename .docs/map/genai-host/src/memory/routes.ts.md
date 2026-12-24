# `genai-host/src/memory/routes.ts`

The Memory window's routes (contract user-memory-wiring, "genai-host Memory routes"): a thin translation of HTTP to…

## Directory

- [`genai-host/src/memory/`](../memory.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleMemory`](#interface-handleMemory) | function | ×1 | ×1 | The answer to a `/memory/*` request, `undefined` for any other path. | `genai-host/src/memory/routes.ts:54-64` |

<a id="interface-handleMemory"></a>

**`handleMemory`** · `genai-host/src/memory/routes.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function handleMemory(request: Request, url: URL, options: UserMemoryOptions = {}): Promise<Response | undefined>
```

The answer to a `/memory/*` request, `undefined` for any other path.
