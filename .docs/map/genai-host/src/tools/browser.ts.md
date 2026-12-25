# `genai-host/src/tools/browser.ts`

The agent tool that drives a thread's own Chrome browser: navigate, click, read pages and take screenshots.

The model sends commands in the style of the agent-browser command line, one or a batch. This file decides which commands are allowed and shapes their results for the model; the browser sessions module runs them. The user can watch the same browser and take control of it.

Consumes:
- The browser sessions adapter, which starts the thread's browser and refuses actions while the user holds control
- The photon image library, to scale and encode screenshots

Provides:
- Screenshots as images for the model, scaled to the pixel budget of the requested level and never enlarged
- Text output capped at 6000 characters, with the full text retrievable by an id

Invariants:
- The flags and commands on the refusal lists, which would name another session, profile or browser or change launch settings, are refused before agent-browser is called
- A command line of several words that starts with a flag is refused: commands are compared by the first word, and the CLI itself accepts global flags before the command
- A command not known as read-only counts as an action, so it is refused while the user holds control
- A batch stops at its first failing command

State:
- The last 10 truncated outputs per session, in memory; the entries of an ended session are not removed

Facts:
- A new agent-browser flag or command that reaches beyond the thread's browser has to be added to the refusal lists: they are deny lists
- Flags are checked only up to a `--` argument
- A bare `snapshot` gets the flags for interactive elements and compact output; any flag given turns these defaults off
- Full-page screenshots taller than two viewports are refused above level low

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserTools`](#interface-browserTools) | constant | ×1 | ×1 | The `browser` tool over the shared production `browserSessions`. | `genai-host/src/tools/browser.ts:78` |
| [`ScreenshotLevel`](#interface-ScreenshotLevel) | type | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:21` |
| [`createBrowserTools`](#interface-createBrowserTools) | function | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:80-148` |

<a id="interface-browserTools"></a>

**`browserTools`** · `genai-host/src/tools/browser.ts:78` · constant · ×1 files · ×1 uses

```ts
export const browserTools: ToolFactory
```

The `browser` tool over the shared production `browserSessions`.

<a id="interface-ScreenshotLevel"></a>

**`ScreenshotLevel`** · `genai-host/src/tools/browser.ts:21` · type · ×0 files · ×0 uses

```ts
export type ScreenshotLevel
```

<a id="interface-createBrowserTools"></a>

**`createBrowserTools`** · `genai-host/src/tools/browser.ts:80-148` · function · ×0 files · ×0 uses

```ts
export function createBrowserTools(browser: AgentBrowser, openPreview: WorkspaceActions["openPreview"]): Tool[]
```
