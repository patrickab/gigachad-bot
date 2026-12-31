# `genai-host/src/tools/browser.ts`

The agent tool that drives a thread's own Chrome browser: navigate, click, read pages and take screenshots.

The model sends commands in the style of the agent-browser command line, one or a batch. This file decides which commands are allowed and shapes their results; the browser sessions module runs them.

Consumes:
- The browser sessions adapter, which starts the thread's browser and refuses actions while the user holds control
- The backend's workspace preview opener, asked before an address of this machine is opened
- harness-bridge's page-after-failure helper
- Bun's image API (`Bun.Image`), which scales and encodes screenshots off the event loop

Provides:
- Screenshots as JPEG images scaled to the pixel budget of the requested level
- Text output capped at 6000 characters, with the full text retrievable by an id
- A failed command answers with the page as it is now

Invariants:
- Flags and commands that would name another session, profile or browser or change launch settings are refused before agent-browser is called
- A command not known as read-only counts as an action, so it is refused while the user holds control
- The backend decides whether an opened local address is the thread's preview and starts it; for an agent this is what starts it
- Screenshots are scaled off the event loop, which genai-host shares with its other requests

State:
- The last truncated outputs per session, in memory

Facts:
- Browsers outlive genai-host only in systemd user scopes; without one the close hook ends them, as nobody else would
- The refusal lists are deny lists: a new agent-browser flag or command that reaches beyond the thread's browser has to be added
- Only `open`, `goto`, `navigate` and `tab` with a localhost or 127.0.0.1 address ask for the workspace preview
- A batch stops at its first failing command
- Full-page screenshots taller than two viewports are refused above level low

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserTools`](#interface-browserTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/browser.ts:75` |
| [`ScreenshotLevel`](#interface-ScreenshotLevel) | type | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:12` |
| [`createBrowserTools`](#interface-createBrowserTools) | function | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:95-167` |
| [`registerBrowserTools`](#interface-registerBrowserTools) | function | ×0 | ×0 | The `browser` tool over `browser`, whose browsers end when idle, with their session and, without a user scope to… | `genai-host/src/tools/browser.ts:78-93` |

<a id="interface-browserTools"></a>

**`browserTools`** · `genai-host/src/tools/browser.ts:75` · constant · ×1 files · ×1 uses

```ts
export const browserTools: ToolFactory
```

<a id="interface-ScreenshotLevel"></a>

**`ScreenshotLevel`** · `genai-host/src/tools/browser.ts:12` · type · ×0 files · ×0 uses

```ts
export type ScreenshotLevel
```

<a id="interface-createBrowserTools"></a>

**`createBrowserTools`** · `genai-host/src/tools/browser.ts:95-167` · function · ×0 files · ×0 uses

```ts
export function createBrowserTools(browser: AgentBrowser, openPreview: OpenPreview): Tool[]
```

<a id="interface-registerBrowserTools"></a>

**`registerBrowserTools`** · `genai-host/src/tools/browser.ts:78-93` · function · ×0 files · ×0 uses

```ts
export function registerBrowserTools({ lifecycle, requestBackend }: ToolDeps, browser: AgentBrowser, hasUserScope = canUseUserScope()): Tool[]
```

The `browser` tool over `browser`, whose browsers end when idle, with their session and, without a user scope to outlive it, with genai-host.
