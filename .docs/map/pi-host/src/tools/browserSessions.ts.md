# `pi-host/src/tools/browserSessions.ts`

The adapter to agent-browser (contract session-browser): one headless Chrome per agent thread, driven by the `browser`…

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`pi-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/tools/browser.ts`](browser.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserSessions`](#interface-browserSessions) | constant | ×2 | ×4 | Production instance, lazy: starts nothing until first used. | `pi-host/src/tools/browserSessions.ts:106-109` |
| [`AgentBrowser`](#interface-AgentBrowser) | type | ×1 | ×3 | What the `browser` tool needs beyond the contract's seam. | `pi-host/src/tools/browserSessions.ts:65-71` |
| [`BrowserCommandOutput`](#interface-BrowserCommandOutput) | type | ×1 | ×1 |  | `pi-host/src/tools/browserSessions.ts:59` |
| [`parseJsonResponse`](#interface-parseJsonResponse) | function | ×1 | ×2 | The `data` of agent-browser's `--json` answer; throws with its `error` when it failed. | `pi-host/src/tools/browserSessions.ts:332-342` |
| [`BrowserCommandRunner`](#interface-BrowserCommandRunner) | type | ×0 | ×0 | Runs agent-browser with `args` (everything after the binary name). | `pi-host/src/tools/browserSessions.ts:62` |
| [`BrowserControl`](#interface-BrowserControl) | type | ×0 | ×0 |  | `pi-host/src/tools/browserSessions.ts:25-32` |
| [`BrowserSessions`](#interface-BrowserSessions) | type | ×0 | ×0 |  | `pi-host/src/tools/browserSessions.ts:34-57` |
| [`BrowserSessionsOptions`](#interface-BrowserSessionsOptions) | type | ×0 | ×0 |  | `pi-host/src/tools/browserSessions.ts:73-81` |
| [`createBrowserSessions`](#interface-createBrowserSessions) | function | ×0 | ×0 |  | `pi-host/src/tools/browserSessions.ts:137-327` |
| [`gpuSettings`](#interface-gpuSettings) | function | ×0 | ×0 | agent-browser's settings that let Chrome draw on the GPU; none where this user can open no render device. | `pi-host/src/tools/browserSessions.ts:112-124` |
| [`scopedAgentBrowserRunner`](#interface-scopedAgentBrowserRunner) | function | ×0 | ×0 | Runs `binary` in its own systemd user scope where available, with the child allowlist plus agent-browser's settings. | `pi-host/src/tools/browserSessions.ts:127-135` |

<a id="interface-browserSessions"></a>

**`browserSessions`** · `pi-host/src/tools/browserSessions.ts:106-109` · constant · ×2 files · ×4 uses

```ts
export const browserSessions: AgentBrowser
```

Production instance, lazy: starts nothing until first used.

<a id="interface-AgentBrowser"></a>

**`AgentBrowser`** · `pi-host/src/tools/browserSessions.ts:65-71` · type · ×1 files · ×3 uses

```ts
export type AgentBrowser
```

What the `browser` tool needs beyond the contract's seam.

<a id="interface-BrowserCommandOutput"></a>

**`BrowserCommandOutput`** · `pi-host/src/tools/browserSessions.ts:59` · type · ×1 files · ×1 uses

```ts
export type BrowserCommandOutput
```

<a id="interface-parseJsonResponse"></a>

**`parseJsonResponse`** · `pi-host/src/tools/browserSessions.ts:332-342` · function · ×1 files · ×2 uses

```ts
export function parseJsonResponse(output: BrowserCommandOutput, args: string[]): JsonResponseData
```

The `data` of agent-browser's `--json` answer; throws with its `error` when it failed.

<a id="interface-BrowserCommandRunner"></a>

**`BrowserCommandRunner`** · `pi-host/src/tools/browserSessions.ts:62` · type · ×0 files · ×0 uses

```ts
export type BrowserCommandRunner
```

Runs agent-browser with `args` (everything after the binary name).

<a id="interface-BrowserControl"></a>

**`BrowserControl`** · `pi-host/src/tools/browserSessions.ts:25-32` · type · ×0 files · ×0 uses

```ts
export type BrowserControl
```

<a id="interface-BrowserSessions"></a>

**`BrowserSessions`** · `pi-host/src/tools/browserSessions.ts:34-57` · type · ×0 files · ×0 uses

```ts
export type BrowserSessions
```

<a id="interface-BrowserSessionsOptions"></a>

**`BrowserSessionsOptions`** · `pi-host/src/tools/browserSessions.ts:73-81` · type · ×0 files · ×0 uses

```ts
export type BrowserSessionsOptions
```

<a id="interface-createBrowserSessions"></a>

**`createBrowserSessions`** · `pi-host/src/tools/browserSessions.ts:137-327` · function · ×0 files · ×0 uses

```ts
export function createBrowserSessions(options: BrowserSessionsOptions): AgentBrowser
```

<a id="interface-gpuSettings"></a>

**`gpuSettings`** · `pi-host/src/tools/browserSessions.ts:112-124` · function · ×0 files · ×0 uses

```ts
export function gpuSettings(deviceDirectory = GPU_DEVICE_DIRECTORY): Record<string, string>
```

agent-browser's settings that let Chrome draw on the GPU; none where this user can open no render device.

<a id="interface-scopedAgentBrowserRunner"></a>

**`scopedAgentBrowserRunner`** · `pi-host/src/tools/browserSessions.ts:127-135` · function · ×0 files · ×0 uses

```ts
export function scopedAgentBrowserRunner(binary: string): BrowserCommandRunner
```

Runs `binary` in its own systemd user scope where available, with the child allowlist plus agent-browser's settings.
