# `genai-host/src/tools/browser.ts`

The `browser` tool of gigachad's MCP tool server (contract session-browser): the model drives its thread's own Chrome…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserTools`](#interface-browserTools) | constant | ×1 | ×1 | The `browser` tool over the shared production `browserSessions`. | `genai-host/src/tools/browser.ts:74` |
| [`ScreenshotLevel`](#interface-ScreenshotLevel) | type | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:17` |
| [`createBrowserTools`](#interface-createBrowserTools) | function | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:76-129` |

<a id="interface-browserTools"></a>

**`browserTools`** · `genai-host/src/tools/browser.ts:74` · constant · ×1 files · ×1 uses

```ts
export const browserTools: ToolFactory
```

The `browser` tool over the shared production `browserSessions`.

<a id="interface-ScreenshotLevel"></a>

**`ScreenshotLevel`** · `genai-host/src/tools/browser.ts:17` · type · ×0 files · ×0 uses

```ts
export type ScreenshotLevel
```

<a id="interface-createBrowserTools"></a>

**`createBrowserTools`** · `genai-host/src/tools/browser.ts:76-129` · function · ×0 files · ×0 uses

```ts
export function createBrowserTools(browser: AgentBrowser): Tool[]
```
