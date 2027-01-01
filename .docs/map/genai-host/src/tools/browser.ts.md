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
- `open <preview address> --fresh-data` restarts the session's app preview on a new copy of the development data
- A preview's data notice (entered data was replaced) appears in the tool's output, each notice once per session

Invariants:
- Flags and commands that would name another session, profile or browser or change launch settings are refused before agent-browser is called
- A command not known as read-only counts as an action, so it is refused while the user holds control
- The backend decides whether an opened local address is the thread's preview and starts it; for an agent this is what starts it
- While the user holds control, `--fresh-data` is refused before the backend is asked: replacing the data cannot wait for agent-browser to refuse the action
- Screenshots are scaled off the event loop, which genai-host shares with its other requests

State:
- The last truncated outputs and the preview notices already shown, per session, in memory

Facts:
- Browsers outlive genai-host only in systemd user scopes; without one the close hook ends them, as nobody else would
- The refusal lists are deny lists: a new agent-browser flag or command that reaches beyond the thread's browser has to be added
- Only `open`, `goto`, `navigate` and `tab` with a localhost or 127.0.0.1 address ask for the workspace preview
- `--fresh-data` is the tool's own flag, stripped before agent-browser (behind `--` it stays text); with a command that opens no local address it is an error
- When the backend answers the preview request with an error, the address is opened as it is, except with `--fresh-data`, which then fails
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
| [`browserTools`](#interface-browserTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/browser.ts:87` |
| [`ScreenshotLevel`](#interface-ScreenshotLevel) | type | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:13` |
| [`createBrowserTools`](#interface-createBrowserTools) | function | ×0 | ×0 |  | `genai-host/src/tools/browser.ts:107-202` |
| [`registerBrowserTools`](#interface-registerBrowserTools) | function | ×0 | ×0 | The `browser` tool over `browser`, whose browsers end when idle, with their session and, without a user scope to… | `genai-host/src/tools/browser.ts:90-105` |

<a id="interface-browserTools"></a>

**`browserTools`** · `genai-host/src/tools/browser.ts:87` · constant · ×1 files · ×1 uses

```ts
export const browserTools: ToolFactory
```

<a id="interface-ScreenshotLevel"></a>

**`ScreenshotLevel`** · `genai-host/src/tools/browser.ts:13` · type · ×0 files · ×0 uses

```ts
export type ScreenshotLevel
```

<a id="interface-createBrowserTools"></a>

**`createBrowserTools`** · `genai-host/src/tools/browser.ts:107-202` · function · ×0 files · ×0 uses

```ts
export function createBrowserTools(browser: AgentBrowser, openPreview: OpenPreview): Tool[]
```

<a id="interface-registerBrowserTools"></a>

**`registerBrowserTools`** · `genai-host/src/tools/browser.ts:90-105` · function · ×0 files · ×0 uses

```ts
export function registerBrowserTools({ lifecycle, requestBackend }: ToolDeps, browser: AgentBrowser, hasUserScope = canUseUserScope()): Tool[]
```

The `browser` tool over `browser`, whose browsers end when idle, with their session and, without a user scope to outlive it, with genai-host.
