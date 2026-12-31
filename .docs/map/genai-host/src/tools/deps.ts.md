# `genai-host/src/tools/deps.ts`

Defines what every agent tool gets from genai-host: sessions, waking, publishing, secrets and calls to the backend.

Tool modules are written against this seam and the tool host implements it, so both are built and tested apart. Beside the types it holds the few helpers by which tools answer a refusal the same way.

Consumes:
- harness-bridge's session, context and tool types
- The backend request function's type and its error for a refused call

Provides:
- The dependency contract, the factory shape every tool module exports and the lifecycle hooks (started, session deleted, close)
- A tool's error answer, and a wrapper that turns a backend refusal into one while other errors are thrown

Invariants:
- A change here is a contract change: every tool module, the host and the fake tool server of the tests build against it
- Secret values come only from `deps.secrets`, which checks the calling role; `requestBackend` refuses the secret routes

Facts:
- A new backend call needs no change here: the tool module names the route and its answer type itself
- UI-only parts and notices are for people and never enter the model's context; injected context is for the agent and is no user message
- For a session that is no gigachad thread a UI-only part is dropped silently, unless the tool asks for a rejection; requesting a secret rejects
- A refused backend call rejects with `BackendError`, which the tool has to turn into its own error result
- genai-host waits at most 3 seconds for the close hooks

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/backend.ts`](backend.ts.md)

## Imported by

- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/childSessions.ts`](childSessions.ts.md)
- [`genai-host/src/tools/findings.ts`](findings.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/memory.ts`](memory.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/tools/runners.ts`](runners.ts.md)
- [`genai-host/src/tools/schedule.ts`](schedule.ts.md)
- [`genai-host/src/tools/secrets.ts`](secrets.ts.md)
- [`genai-host/src/tools/sessionLog.ts`](sessionLog.ts.md)
- [`genai-host/src/tools/subagents.ts`](subagents.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](zettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFactory`](#interface-ToolFactory) | type | ×18 | ×18 |  | `genai-host/src/tools/deps.ts:56` |
| [`ToolDeps`](#interface-ToolDeps) | type | ×9 | ×12 |  | `genai-host/src/tools/deps.ts:6-32` |
| [`answerUnlessRefused`](#interface-answerUnlessRefused) | function | ×6 | ×15 | The text `ask` answers; a refusal of the backend becomes the tool's error answer, anything else is thrown. | `genai-host/src/tools/deps.ts:61-68` |
| [`refusal`](#interface-refusal) | constant | ×5 | ×25 |  | `genai-host/src/tools/deps.ts:58` |
| [`AppThreadTool`](#interface-AppThreadTool) | type | ×3 | ×6 | A tool only threads started in the app may get, never a Pi running in a terminal. | `genai-host/src/tools/deps.ts:71` |
| [`PublishedUiPart`](#interface-PublishedUiPart) | type | ×1 | ×2 | A UI-only part a tool publishes by itself, outside a call's result. | `genai-host/src/tools/deps.ts:45` |
| [`SecretStore`](#interface-SecretStore) | type | ×1 | ×1 |  | `genai-host/src/tools/deps.ts:47-54` |
| [`isForAppThreadsOnly`](#interface-isForAppThreadsOnly) | function | ×1 | ×1 |  | `genai-host/src/tools/deps.ts:73-75` |
| [`ToolLifecycle`](#interface-ToolLifecycle) | type | ×0 | ×0 | Hooks a tool factory registers while it is called; one that rejects is logged and stops neither the others nor the host. | `genai-host/src/tools/deps.ts:35-42` |

<a id="interface-ToolFactory"></a>

**`ToolFactory`** · `genai-host/src/tools/deps.ts:56` · type · ×18 files · ×18 uses

```ts
export type ToolFactory
```

<a id="interface-ToolDeps"></a>

**`ToolDeps`** · `genai-host/src/tools/deps.ts:6-32` · type · ×9 files · ×12 uses

```ts
export type ToolDeps
```

<a id="interface-answerUnlessRefused"></a>

**`answerUnlessRefused`** · `genai-host/src/tools/deps.ts:61-68` · function · ×6 files · ×15 uses

```ts
export async function answerUnlessRefused(ask: () => Promise<string>): Promise<ToolResult>
```

The text `ask` answers; a refusal of the backend becomes the tool's error answer, anything else is thrown.

<a id="interface-refusal"></a>

**`refusal`** · `genai-host/src/tools/deps.ts:58` · constant · ×5 files · ×25 uses

```ts
export const refusal
```

<a id="interface-AppThreadTool"></a>

**`AppThreadTool`** · `genai-host/src/tools/deps.ts:71` · type · ×3 files · ×6 uses

```ts
export type AppThreadTool
```

A tool only threads started in the app may get, never a Pi running in a terminal.

<a id="interface-PublishedUiPart"></a>

**`PublishedUiPart`** · `genai-host/src/tools/deps.ts:45` · type · ×1 files · ×2 uses

```ts
export type PublishedUiPart
```

A UI-only part a tool publishes by itself, outside a call's result.

<a id="interface-SecretStore"></a>

**`SecretStore`** · `genai-host/src/tools/deps.ts:47-54` · type · ×1 files · ×1 uses

```ts
export type SecretStore
```

<a id="interface-isForAppThreadsOnly"></a>

**`isForAppThreadsOnly`** · `genai-host/src/tools/deps.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function isForAppThreadsOnly(tool: Tool): tool is AppThreadTool
```

<a id="interface-ToolLifecycle"></a>

**`ToolLifecycle`** · `genai-host/src/tools/deps.ts:35-42` · type · ×0 files · ×0 uses

```ts
export type ToolLifecycle
```

Hooks a tool factory registers while it is called; one that rejects is logged and stops neither the others nor the host.
