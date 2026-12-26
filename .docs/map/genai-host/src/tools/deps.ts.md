# `genai-host/src/tools/deps.ts`

Defines what every agent tool gets from genai-host: sessions, waking, publishing, secrets and calls to the backend.

It holds types only. Tool modules are written against this seam and the tool host implements it, so both are built and tested apart.

Consumes:
- harness-bridge's session, context and tool types
- The type of the backend request function

Provides:
- The dependency contract and the factory shape every tool module exports

Invariants:
- A change here is a contract change: every tool module, the host and the fake tool server of the tests build against it
- Secret values reach a tool through the secret store only, which checks the calling role

Facts:
- A new backend call needs no change here: the tool module names the route and its answer type itself
- A tool that goes on working after its call returned must wake or inform its agent through these dependencies, not through the call's own context
- UI-only parts and notices are for people and never enter the model's context; injected context is for the agent and is no user message
- For a session that is no gigachad thread a UI-only part is dropped silently, unless the tool asks for a rejection; requesting a secret rejects
- A refused backend call rejects with `BackendError`, which the tool has to turn into its own error result
- The deps offer no method of their own to create a thread or send it a user message: a session is reached by wake or injected context

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/backend.ts`](backend.ts.md)

## Imported by

- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/findings.ts`](findings.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/intercom.ts`](intercom.ts.md)
- [`genai-host/src/tools/memory.ts`](memory.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/tools/runners.ts`](runners.ts.md)
- [`genai-host/src/tools/secrets.ts`](secrets.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFactory`](#interface-ToolFactory) | type | ×14 | ×14 | Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`. | `genai-host/src/tools/deps.ts:62` |
| [`ToolDeps`](#interface-ToolDeps) | type | ×7 | ×15 | What a tool module gets; one instance per genai-host process. | `genai-host/src/tools/deps.ts:15-38` |
| [`KnownSession`](#interface-KnownSession) | type | ×2 | ×2 |  | `genai-host/src/tools/deps.ts:43-50` |
| [`PublishedUiPart`](#interface-PublishedUiPart) | type | ×1 | ×2 | A UI-only part a tool publishes by itself, outside a call's result (so without a call id). | `genai-host/src/tools/deps.ts:41` |
| [`SecretStore`](#interface-SecretStore) | type | ×1 | ×1 |  | `genai-host/src/tools/deps.ts:52-59` |

<a id="interface-ToolFactory"></a>

**`ToolFactory`** · `genai-host/src/tools/deps.ts:62` · type · ×14 files · ×14 uses

```ts
export type ToolFactory
```

Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`.

<a id="interface-ToolDeps"></a>

**`ToolDeps`** · `genai-host/src/tools/deps.ts:15-38` · type · ×7 files · ×15 uses

```ts
export type ToolDeps
```

What a tool module gets; one instance per genai-host process.

<a id="interface-KnownSession"></a>

**`KnownSession`** · `genai-host/src/tools/deps.ts:43-50` · type · ×2 files · ×2 uses

```ts
export type KnownSession
```

<a id="interface-PublishedUiPart"></a>

**`PublishedUiPart`** · `genai-host/src/tools/deps.ts:41` · type · ×1 files · ×2 uses

```ts
export type PublishedUiPart
```

A UI-only part a tool publishes by itself, outside a call's result (so without a call id).

<a id="interface-SecretStore"></a>

**`SecretStore`** · `genai-host/src/tools/deps.ts:52-59` · type · ×1 files · ×1 uses

```ts
export type SecretStore
```
