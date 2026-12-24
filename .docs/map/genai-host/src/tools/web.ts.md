# `genai-host/src/tools/web.ts`

The web_search and web_fetch MCP tools, ported from pi-web-access, configured by the owner's web-search.json.

Search routing and API keys come from <PI_CODING_AGENT_DIR or ~/.pi/agent>/web-search.json or env, read on every call: a global per-host setting with no role or project scope.

Consumes:
- web-search.json in the Pi agent dir
- OPENAI_API_KEY, EXA_API_KEY, BRAVE_API_KEY

Provides:
- webTools factory

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`webTools`](#interface-webTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/web.ts:589-618` |

<a id="interface-webTools"></a>

**`webTools`** · `genai-host/src/tools/web.ts:589-618` · constant · ×1 files · ×1 uses

```ts
export const webTools: ToolFactory
```
