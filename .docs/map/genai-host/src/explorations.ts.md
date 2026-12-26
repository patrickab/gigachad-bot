# `genai-host/src/explorations.ts`

HTTP routes of the app's Findings panel, answered from memory-store's exploration library.

The panel's reads and the user's dismiss, reopen and clean-up arrive here; the library owns the store and the panel's order.

Consumes:
- The exploration library's panel functions
- The factory's explainer clean-up, started through `explainers.ts`

Provides:
- The `/explorations/*` routes with refusals as `{code, message}`

Facts:
- Each panel request reads the repository's logs anew; nothing here tells a client of a change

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
