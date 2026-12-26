# `genai-host/src/tools/browserSessions.ts`

Runs one headless Chrome per agent thread through agent-browser: start, control hand-over, idle release, clean-up.

Both the agent's browser tool and the user's live Browser panel work on the same browser of a thread. This adapter starts it on first use, tracks whether agent or user is in control, and closes browsers nobody uses, because a rendering headless Chrome costs whole CPU cores.

Consumes:
- The agent-browser command line, version 0.45.0 or newer, and its JSON answers
- systemd-run where available, so browsers outlive a restart of genai-host, use at most 2 cores each and are counted by the agent factory
- A render device under /dev/dri the user can open; without one Chrome draws on the CPU

Provides:
- Command execution on a thread's browser, starting it when none runs
- The port of the browser's live picture stream
- Control state with change notifications
- Release of idle browsers: closed after 10 minutes unused and unwatched, logins kept
- Screenshots taken without a path of their own are removed with the thread's profile

Invariants:
- This is the only code in genai-host that starts agent-browser and names its sessions; the browser tool builds the commands it runs, and the agent factory runs agent-browser with code of its own
- An action command is refused while a person holds control
- A browser with a viewer or a running agent action is not released as idle
- Releasing keeps the Chrome profile; only closing for a deleted thread removes it

State:
- Control, viewer counts, viewports and last-use times in memory
- Persistent Chrome profiles in $GIGACHAD_TOOLS_STATE_DIR/browser/<session name>, screenshots in their screenshots/ folder

Facts:
- --screenshot-dir points into the profile because agent-browser's default screenshot folder is shared and never emptied; screenshots therefore stay until the thread is deleted
- Read the stream port anew for every connection: a restarted browser gets a new one
- Session names are a hash of the thread id, so a restarted genai-host finds a running browser again
- Development and production share agent-browser's session list: only a profile under this instance's own root marks a leftover browser as ours to close
- A browser left by an earlier genai-host counts as used when first seen, so it lives another idle period
- The idle window starts when the last viewer leaves, not at the last command
- agent-browser's own idle timer is not enough: a browser ran on for hours with it
- A failed version check is not remembered, so an upgraded agent-browser works without a restart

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
| [`AgentBrowser`](#interface-AgentBrowser) | type | ×2 | ×4 | What the `browser` tool needs beyond the contract's seam. | `genai-host/src/tools/browserSessions.ts:73-81` |
| [`browserSessions`](#interface-browserSessions) | constant | ×2 | ×3 | Production instance, lazy: starts nothing until first used. | `genai-host/src/tools/browserSessions.ts:121-125` |
| [`BrowserCommandOutput`](#interface-BrowserCommandOutput) | type | ×1 | ×1 |  | `genai-host/src/tools/browserSessions.ts:67` |
| [`parseJsonResponse`](#interface-parseJsonResponse) | function | ×1 | ×2 | The `data` of agent-browser's `--json` answer; throws with its `error` when it failed. | `genai-host/src/tools/browserSessions.ts:380-390` |
| [`BrowserCommandRunner`](#interface-BrowserCommandRunner) | type | ×0 | ×0 | Runs agent-browser with `args` (everything after the binary name). | `genai-host/src/tools/browserSessions.ts:70` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:31-38` |
| [`BrowserSessions`](#interface-BrowserSessions) | type | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:40-65` |
| [`BrowserSessionsOptions`](#interface-BrowserSessionsOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:83-95` |
| [`createBrowserSessions`](#interface-createBrowserSessions) | function | ×0 | ×0 |  | `genai-host/src/tools/browserSessions.ts:151-375` |
| [`gpuSettings`](#interface-gpuSettings) | function | ×0 | ×0 | agent-browser's settings that let Chrome draw on the GPU; none where this user can open no render device. | `genai-host/src/tools/browserSessions.ts:128-140` |
| [`scopedAgentBrowserRunner`](#interface-scopedAgentBrowserRunner) | function | ×0 | ×0 | Runs `binary` in its own scope of the browser slice where available, with the child allowlist plus agent-browser's… | `genai-host/src/tools/browserSessions.ts:143-149` |

<a id="interface-AgentBrowser"></a>

**`AgentBrowser`** · `genai-host/src/tools/browserSessions.ts:73-81` · type · ×2 files · ×4 uses

```ts
export type AgentBrowser
```

What the `browser` tool needs beyond the contract's seam.

<a id="interface-browserSessions"></a>

**`browserSessions`** · `genai-host/src/tools/browserSessions.ts:121-125` · constant · ×2 files · ×3 uses

```ts
export const browserSessions: AgentBrowser
```

Production instance, lazy: starts nothing until first used.

<a id="interface-BrowserCommandOutput"></a>

**`BrowserCommandOutput`** · `genai-host/src/tools/browserSessions.ts:67` · type · ×1 files · ×1 uses

```ts
export type BrowserCommandOutput
```

<a id="interface-parseJsonResponse"></a>

**`parseJsonResponse`** · `genai-host/src/tools/browserSessions.ts:380-390` · function · ×1 files · ×2 uses

```ts
export function parseJsonResponse(output: BrowserCommandOutput, args: string[]): JsonResponseData
```

The `data` of agent-browser's `--json` answer; throws with its `error` when it failed.

<a id="interface-BrowserCommandRunner"></a>

**`BrowserCommandRunner`** · `genai-host/src/tools/browserSessions.ts:70` · type · ×0 files · ×0 uses

```ts
export type BrowserCommandRunner
```

Runs agent-browser with `args` (everything after the binary name).

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `genai-host/src/tools/browserSessions.ts:31-38` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

<a id="interface-BrowserSessions"></a>

**`BrowserSessions`** · `genai-host/src/tools/browserSessions.ts:40-65` · type · ×0 files · ×0 uses

```ts
export type BrowserSessions
```

<a id="interface-BrowserSessionsOptions"></a>

**`BrowserSessionsOptions`** · `genai-host/src/tools/browserSessions.ts:83-95` · type · ×0 files · ×0 uses

```ts
export type BrowserSessionsOptions
```

<a id="interface-createBrowserSessions"></a>

**`createBrowserSessions`** · `genai-host/src/tools/browserSessions.ts:151-375` · function · ×0 files · ×0 uses

```ts
export function createBrowserSessions(options: BrowserSessionsOptions): AgentBrowser
```

<a id="interface-gpuSettings"></a>

**`gpuSettings`** · `genai-host/src/tools/browserSessions.ts:128-140` · function · ×0 files · ×0 uses

```ts
export function gpuSettings(deviceDirectory = GPU_DEVICE_DIRECTORY): Record<string, string>
```

agent-browser's settings that let Chrome draw on the GPU; none where this user can open no render device.

<a id="interface-scopedAgentBrowserRunner"></a>

**`scopedAgentBrowserRunner`** · `genai-host/src/tools/browserSessions.ts:143-149` · function · ×0 files · ×0 uses

```ts
export function scopedAgentBrowserRunner(binary: string): BrowserCommandRunner
```

Runs `binary` in its own scope of the browser slice where available, with the child allowlist plus agent-browser's settings.
