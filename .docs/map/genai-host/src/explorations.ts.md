# `genai-host/src/explorations.ts`

The app's Findings panel over HTTP, from memory-store's `exploration` plugin, which owns the store and the order of the…

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/explainers.ts`](explainers.ts.md)

## Imported by

- [`genai-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleExplorations`](#interface-handleExplorations) | function | ×1 | ×1 | The answer to an `/explorations` request, `undefined` for any other path. | `genai-host/src/explorations.ts:128-140` |

<a id="interface-handleExplorations"></a>

**`handleExplorations`** · `genai-host/src/explorations.ts:128-140` · function · ×1 files · ×1 uses

```ts
export async function handleExplorations(request: Request, url: URL, options: Options = {}): Promise<Response | undefined>
```

The answer to an `/explorations` request, `undefined` for any other path.
