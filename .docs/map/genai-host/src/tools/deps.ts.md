# `genai-host/src/tools/deps.ts`

Defines what every agent tool gets from genai-host: sessions, waking, secrets, widgets, plugins, workspaces.

It holds types only. Tool modules are written against this seam and the tool host implements it, so both are built and tested apart.

Consumes:
- harness-bridge's session, context and tool types

Provides:
- The dependency contract and the factory shape every tool module exports

Invariants:
- A change here is a contract change: every tool module, the host and the fake tool server of the tests build against it

Facts:
- The implementation is host.ts in this directory, although the header comment names the engine folder
- A tool that goes on working after its call returned must wake or inform its agent through these dependencies, not through the call's own context
- UI-only parts and notices are for people and never enter the model's context; injected context is for the agent and is no user message
- Requesting a secret and saving a widget reject for a session that is no gigachad thread, while reading a widget answers undefined and UI-only parts are dropped silently
- A refused plugin or workspace call rejects with `BackendError`, which the tool has to turn into its own error result

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/intercom.ts`](intercom.ts.md)
- [`genai-host/src/tools/memory.ts`](memory.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/tools/secrets.ts`](secrets.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFactory`](#interface-ToolFactory) | type | ×12 | ×12 | Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`. | `genai-host/src/tools/deps.ts:106` |
| [`ToolDeps`](#interface-ToolDeps) | type | ×5 | ×13 | What a tool module gets; one instance per genai-host process. | `genai-host/src/tools/deps.ts:12-33` |
| [`KnownSession`](#interface-KnownSession) | type | ×2 | ×2 |  | `genai-host/src/tools/deps.ts:87-94` |
| [`Widget`](#interface-Widget) | type | ×2 | ×4 | One version of a page `show_widget` shows; `widget` is its id in the thread. | `genai-host/src/tools/deps.ts:75` |
| [`PluginCall`](#interface-PluginCall) | type | ×1 | ×1 |  | `genai-host/src/tools/deps.ts:44` |
| [`PublishedUiPart`](#interface-PublishedUiPart) | type | ×1 | ×1 | A UI-only part a tool publishes by itself, outside a call's result (so without a call id). | `genai-host/src/tools/deps.ts:85` |
| [`ReviewRequest`](#interface-ReviewRequest) | type | ×1 | ×1 | What a review of the session's work starts with. | `genai-host/src/tools/deps.ts:56` |
| [`SecretStore`](#interface-SecretStore) | type | ×1 | ×1 |  | `genai-host/src/tools/deps.ts:96-103` |
| [`WorkspaceActions`](#interface-WorkspaceActions) | type | ×1 | ×1 | Review and merge of the workspace the session's thread works in, and its way back into a worktree; a refusal rejects… | `genai-host/src/tools/deps.ts:59-72` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | type | ×1 | ×2 | A plugin of a project with its actions; `error` says why they cannot be listed. | `genai-host/src/tools/deps.ts:36-42` |
| [`PluginStore`](#interface-PluginStore) | type | ×0 | ×0 | The plugins of the project a workspace belongs to; a refusal rejects with `BackendError`. | `genai-host/src/tools/deps.ts:47-50` |
| [`WidgetStore`](#interface-WidgetStore) | type | ×0 | ×0 |  | `genai-host/src/tools/deps.ts:77-82` |

<a id="interface-ToolFactory"></a>

**`ToolFactory`** · `genai-host/src/tools/deps.ts:106` · type · ×12 files · ×12 uses

```ts
export type ToolFactory
```

Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`.

<a id="interface-ToolDeps"></a>

**`ToolDeps`** · `genai-host/src/tools/deps.ts:12-33` · type · ×5 files · ×13 uses

```ts
export type ToolDeps
```

What a tool module gets; one instance per genai-host process.

<a id="interface-KnownSession"></a>

**`KnownSession`** · `genai-host/src/tools/deps.ts:87-94` · type · ×2 files · ×2 uses

```ts
export type KnownSession
```

<a id="interface-Widget"></a>

**`Widget`** · `genai-host/src/tools/deps.ts:75` · type · ×2 files · ×4 uses

```ts
export type Widget
```

One version of a page `show_widget` shows; `widget` is its id in the thread.

<a id="interface-PluginCall"></a>

**`PluginCall`** · `genai-host/src/tools/deps.ts:44` · type · ×1 files · ×1 uses

```ts
export type PluginCall
```

<a id="interface-PublishedUiPart"></a>

**`PublishedUiPart`** · `genai-host/src/tools/deps.ts:85` · type · ×1 files · ×1 uses

```ts
export type PublishedUiPart
```

A UI-only part a tool publishes by itself, outside a call's result (so without a call id).

<a id="interface-ReviewRequest"></a>

**`ReviewRequest`** · `genai-host/src/tools/deps.ts:56` · type · ×1 files · ×1 uses

```ts
export type ReviewRequest
```

What a review of the session's work starts with.
- `afterMerge`: the agent's notes for its turn after the merge, "" for none
- `newWorktree`: that turn goes on in a fresh worktree; else it reports from the repository's main checkout
- `changelog`: describes the merge, "" for none

<a id="interface-SecretStore"></a>

**`SecretStore`** · `genai-host/src/tools/deps.ts:96-103` · type · ×1 files · ×1 uses

```ts
export type SecretStore
```

<a id="interface-WorkspaceActions"></a>

**`WorkspaceActions`** · `genai-host/src/tools/deps.ts:59-72` · type · ×1 files · ×1 uses

```ts
export type WorkspaceActions
```

Review and merge of the workspace the session's thread works in, and its way back into a worktree; a refusal rejects with `BackendError`.

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `genai-host/src/tools/deps.ts:36-42` · type · ×1 files · ×2 uses

```ts
export type WorkspacePlugin
```

A plugin of a project with its actions; `error` says why they cannot be listed.

<a id="interface-PluginStore"></a>

**`PluginStore`** · `genai-host/src/tools/deps.ts:47-50` · type · ×0 files · ×0 uses

```ts
export type PluginStore
```

The plugins of the project a workspace belongs to; a refusal rejects with `BackendError`.

<a id="interface-WidgetStore"></a>

**`WidgetStore`** · `genai-host/src/tools/deps.ts:77-82` · type · ×0 files · ×0 uses

```ts
export type WidgetStore
```
