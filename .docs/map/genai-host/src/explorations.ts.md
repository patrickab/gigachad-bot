# `genai-host/src/explorations.ts`

HTTP routes of the app's Findings panel, answered from memory-store's exploration library.

The panel's reads and the user's dismiss, reopen and clean-up arrive here; the library owns the store and the panel's order.

Consumes:
- The exploration library's panel functions
- The factory's explainer clean-up, started through explainers.ts

Provides:
- The /explorations/* routes with refusals as `{code, message}`

Facts:
- Reopening goes log by log: a refusal on a later log leaves the findings of the earlier ones reopened
- The `session` parameter also matches findings whose plan came from such a chat (memory-store's behaviour)
- The routes need the full token
- Each panel request reads the repository's logs anew; nothing here tells a client of a change

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](answer-schemas.ts.md)
- [`genai-host/src/auth.ts`](auth.ts.md)
- [`genai-host/src/explainers.ts`](explainers.ts.md)
- [`genai-host/src/json.ts`](json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleExplorations`](#interface-handleExplorations) | function | ×1 | ×1 |  | `genai-host/src/explorations.ts:113-125` |

<a id="interface-handleExplorations"></a>

**`handleExplorations`** · `genai-host/src/explorations.ts:113-125` · function · ×1 files · ×1 uses

```ts
export async function handleExplorations(request: Request, url: URL, options: Options = {}): Promise<Response | undefined>
```
