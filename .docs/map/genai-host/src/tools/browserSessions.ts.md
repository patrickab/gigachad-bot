# `genai-host/src/tools/browserSessions.ts`

Runs one headless Chrome per agent thread through agent-browser: start, control hand-over, idle release, clean-up.

Both the agent's browser tool and the user's live Browser panel work on the same browser of a thread. This adapter starts it on first use, tracks who is in control and closes browsers nobody uses, because a rendering headless Chrome costs whole CPU cores.

Consumes:
- The agent-browser command line, version 0.45.0 or newer, and its JSON answers
- systemd-run where available, for a shared browser slice with a CPU limit
- A render device under /dev/dri the user can open; without one Chrome draws on the CPU

Provides:
- Command execution on a thread's browser, starting it when none runs
- The port of the browser's live picture stream
- Control state with change notifications
- Release of idle browsers, keeping the profile: after 10 minutes unused and unwatched, or after 5 minutes unused while the machine is scarce even when watched

Invariants:
- An agent-browser session is named from a hash of the thread id, so a restarted genai-host finds a running browser again
- An open panel calls `runningStreamPort` and `setViewport` by itself, so neither may start a browser
- The stream port changes with every start of the daemon, so it is never cached
- The agent acting or a human in control keeps a browser from idle release, even while the machine is scarce
- An action command is refused while a person holds control
- Releasing keeps the Chrome profile; only closing for a deleted thread removes it

State:
- Control, viewer counts, viewports and last-use times in memory; the viewport is remembered per session, so that a start running meanwhile does not reset it to the default
- Persistent Chrome profiles in $GIGACHAD_TOOLS_STATE_DIR/browser/<session name>; a `<name>.deleted` file beside one is a pending deletion

Facts:
- Removing a `.deleted` file by hand leaves its browser and profile behind
- agent-browser's own idle timer is not enough (a browser ran on for hours), hence `releaseIdle`
- A close that fails, or leaves Chrome running, rejects and is tried again
- Development and production share agent-browser's session list: only a profile under this instance's own root marks a leftover as ours
- --screenshot-dir points into the profile because agent-browser's default screenshot folder is shared and never emptied

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/machineScarcity.ts`](../machineScarcity.ts.md)
- [`genai-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentBrowser`](#interface-AgentBrowser) | type | ×2 | ×4 | What the `browser` tool needs beyond the contract's seam. | `genai-host/src/tools/browserSessions.ts:78-86` |
| [`browserSessions`](#interface-browserSessions) | constant | ×2 | ×3 | Production instance, lazy: starts nothing until first used. | `genai-host/src/tools/browserSessions.ts:130-134` |
| [`BrowserCommandOutput`](#interface-BrowserCommandOutput) | type | ×1 | ×1 |  | `genai-host/src/tools/browserSessions.ts:72` |
| [`parseJsonResponse`](#interface-parseJsonResponse) | function | ×1 | ×2 | The `data` of agent-browser's `--json` answer; throws with its `error` when it failed. | `genai-host/src/tools/browserSessions.ts:395-405` |
| [`BrowserCommandRunner`](#interface-BrowserCommandRunner) | type | ×0 | ×0 | Runs agent-browser with `args` (everything after the binary name). | `genai-host/src/tools/browserSessions.ts:75` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:31-38` |
| [`BrowserPageCopy`](#interface-BrowserPageCopy) | type | ×0 | ×0 | What another browser needs to open the same page in the same state. | `genai-host/src/tools/browserSessions.ts:41` |
| [`BrowserSessions`](#interface-BrowserSessions) | type | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:43-70` |
| [`BrowserSessionsOptions`](#interface-BrowserSessionsOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:88-100` |
| [`chromeSettings`](#interface-chromeSettings) | function | ×0 | ×0 | agent-browser's Chrome arguments: reduced motion always, GPU drawing where this user can open a render device. | `genai-host/src/tools/browserSessions.ts:137-149` |
| [`createBrowserSessions`](#interface-createBrowserSessions) | function | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:160-390` |
| [`scopedAgentBrowserRunner`](#interface-scopedAgentBrowserRunner) | function | ×0 | ×0 | Runs `binary` in its own scope of the browser slice where available, with the child allowlist plus agent-browser's… | `genai-host/src/tools/browserSessions.ts:152-158` |

<a id="interface-AgentBrowser"></a>

**`AgentBrowser`** · `genai-host/src/tools/browserSessions.ts:78-86` · type · ×2 files · ×4 uses

```ts
export type AgentBrowser
```

What the `browser` tool needs beyond the contract's seam.

<a id="interface-browserSessions"></a>

**`browserSessions`** · `genai-host/src/tools/browserSessions.ts:130-134` · constant · ×2 files · ×3 uses

```ts
export const browserSessions: AgentBrowser
```

Production instance, lazy: starts nothing until first used.

<a id="interface-BrowserCommandOutput"></a>

**`BrowserCommandOutput`** · `genai-host/src/tools/browserSessions.ts:72` · type · ×1 files · ×1 uses

```ts
export type BrowserCommandOutput
```

<a id="interface-parseJsonResponse"></a>

**`parseJsonResponse`** · `genai-host/src/tools/browserSessions.ts:395-405` · function · ×1 files · ×2 uses

```ts
export function parseJsonResponse(output: BrowserCommandOutput, args: string[]): JsonResponseData
```

The `data` of agent-browser's `--json` answer; throws with its `error` when it failed.

<a id="interface-BrowserCommandRunner"></a>

**`BrowserCommandRunner`** · `genai-host/src/tools/browserSessions.ts:75` · type · ×0 files · ×0 uses

```ts
export type BrowserCommandRunner
```

Runs agent-browser with `args` (everything after the binary name).

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `genai-host/src/tools/browserSessions.ts:31-38` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

<a id="interface-BrowserPageCopy"></a>

**`BrowserPageCopy`** · `genai-host/src/tools/browserSessions.ts:41` · type · ×0 files · ×0 uses

```ts
export type BrowserPageCopy
```

What another browser needs to open the same page in the same state.

<a id="interface-BrowserSessions"></a>

**`BrowserSessions`** · `genai-host/src/tools/browserSessions.ts:43-70` · type · ×0 files · ×0 uses

```ts
export type BrowserSessions
```

<a id="interface-BrowserSessionsOptions"></a>

**`BrowserSessionsOptions`** · `genai-host/src/tools/browserSessions.ts:88-100` · type · ×0 files · ×0 uses

```ts
export type BrowserSessionsOptions
```

<a id="interface-chromeSettings"></a>

**`chromeSettings`** · `genai-host/src/tools/browserSessions.ts:137-149` · function · ×0 files · ×0 uses

```ts
export function chromeSettings(deviceDirectory = GPU_DEVICE_DIRECTORY): Record<string, string>
```

agent-browser's Chrome arguments: reduced motion always, GPU drawing where this user can open a render device.

<a id="interface-createBrowserSessions"></a>

**`createBrowserSessions`** · `genai-host/src/tools/browserSessions.ts:160-390` · function · ×0 files · ×0 uses

```ts
export function createBrowserSessions(options: BrowserSessionsOptions): AgentBrowser
```

<a id="interface-scopedAgentBrowserRunner"></a>

**`scopedAgentBrowserRunner`** · `genai-host/src/tools/browserSessions.ts:152-158` · function · ×0 files · ×0 uses

```ts
export function scopedAgentBrowserRunner(binary: string): BrowserCommandRunner
```

Runs `binary` in its own scope of the browser slice where available, with the child allowlist plus agent-browser's settings.
