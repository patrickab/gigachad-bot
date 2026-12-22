# `pi-host/src/tools/deps.ts`

The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module…

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imported by

- [`pi-host/src/tools/browser.ts`](browser.ts.md)
- [`pi-host/src/tools/host.ts`](host.ts.md)
- [`pi-host/src/tools/index.ts`](index.ts.md)
- [`pi-host/src/tools/intercom.ts`](intercom.ts.md)
- [`pi-host/src/tools/memory.ts`](memory.ts.md)
- [`pi-host/src/tools/process.ts`](process.ts.md)
- [`pi-host/src/tools/secrets.ts`](secrets.ts.md)
- [`pi-host/src/tools/web.ts`](web.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFactory`](#interface-ToolFactory) | type | ×8 | ×8 | Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`. | `pi-host/src/tools/deps.ts:45` |
| [`ToolDeps`](#interface-ToolDeps) | type | ×4 | ×10 | What a tool module gets; one instance per pi-host process. | `pi-host/src/tools/deps.ts:12-28` |
| [`KnownSession`](#interface-KnownSession) | type | ×2 | ×2 |  | `pi-host/src/tools/deps.ts:33` |
| [`PublishedUiPart`](#interface-PublishedUiPart) | type | ×1 | ×1 | A UI-only part a tool publishes by itself, outside a call's result (so without a call id). | `pi-host/src/tools/deps.ts:31` |
| [`SecretStore`](#interface-SecretStore) | type | ×1 | ×1 |  | `pi-host/src/tools/deps.ts:35-42` |

<a id="interface-ToolFactory"></a>

**`ToolFactory`** · `pi-host/src/tools/deps.ts:45` · type · ×8 files · ×8 uses

```ts
export type ToolFactory
```

Every tool module exports one: `processTools`, `webTools`, `intercomTools`, `secretTools`.

<a id="interface-ToolDeps"></a>

**`ToolDeps`** · `pi-host/src/tools/deps.ts:12-28` · type · ×4 files · ×10 uses

```ts
export type ToolDeps
```

What a tool module gets; one instance per pi-host process.

<a id="interface-KnownSession"></a>

**`KnownSession`** · `pi-host/src/tools/deps.ts:33` · type · ×2 files · ×2 uses

```ts
export type KnownSession
```

<a id="interface-PublishedUiPart"></a>

**`PublishedUiPart`** · `pi-host/src/tools/deps.ts:31` · type · ×1 files · ×1 uses

```ts
export type PublishedUiPart
```

A UI-only part a tool publishes by itself, outside a call's result (so without a call id).

<a id="interface-SecretStore"></a>

**`SecretStore`** · `pi-host/src/tools/deps.ts:35-42` · type · ×1 files · ×1 uses

```ts
export type SecretStore
```
