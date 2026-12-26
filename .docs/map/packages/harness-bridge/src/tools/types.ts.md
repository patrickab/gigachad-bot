# `packages/harness-bridge/src/tools/types.ts`

Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access.

The kit serves a consumer's tools to every agent thread, whatever harness runs it. These shapes are what a consumer writes its tools against, and what the role runner uses to give a session its tools.

Consumes:
- The engine contract alone; no engine adapter

Provides:
- The contract between a consumer's tools, the tool server and the code that starts sessions
- Two optional tool fields: a listing per role (`listingFor`) and ordered calls within a thread (`inOrder`)

Invariants:
- Only a result's text and images reach the model; UI-only content goes to the consumer
- A grant's token resolves to nothing until it is bound to a session

Facts:
- A tool's input schema is only shown to the harness; the kit does not check input against it, so the tool must
- A tool's context stays usable after the call returned, for work that goes on in the background
- A tool wakes its session with one line only; a wake with a whole text goes through the server
- Status lines and notices never appear in an engine transcript: the consumer gets them through its callback
- The server's name must match the server name a role file uses

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)
- [`packages/harness-bridge/src/tools/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](mcp.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolServer`](#interface-ToolServer) | interface | ×3 | ×3 |  | `packages/harness-bridge/src/tools/types.ts:106-121` |
| [`ToolGrant`](#interface-ToolGrant) | type | ×2 | ×3 |  | `packages/harness-bridge/src/tools/types.ts:123-130` |
| [`FixedToken`](#interface-FixedToken) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:31` |
| [`ThreadItemPart`](#interface-ThreadItemPart) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:79-84` |
| [`Tool`](#interface-Tool) | type | ×1 | ×3 |  | `packages/harness-bridge/src/tools/types.ts:33-47` |
| [`ToolContext`](#interface-ToolContext) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:49-61` |
| [`ToolResult`](#interface-ToolResult) | type | ×1 | ×3 |  | `packages/harness-bridge/src/tools/types.ts:63-71` |
| [`ToolServerOptions`](#interface-ToolServerOptions) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:10-29` |
| [`UiOnlyPart`](#interface-UiOnlyPart) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/types.ts:86-98` |
| [`WakeContext`](#interface-WakeContext) | type | ×1 | ×1 | A wake whose agent gets more than the line its user sees: `text` whole, `summary` a wake line. `react: false` starts no… | `packages/harness-bridge/src/tools/types.ts:104` |
| [`ToolImage`](#interface-ToolImage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/types.ts:73-77` |

<a id="interface-ToolServer"></a>

**`ToolServer`** · `packages/harness-bridge/src/tools/types.ts:106-121` · interface · ×3 files · ×3 uses

```ts
export interface ToolServer
```

<a id="interface-ToolGrant"></a>

**`ToolGrant`** · `packages/harness-bridge/src/tools/types.ts:123-130` · type · ×2 files · ×3 uses

```ts
export type ToolGrant
```

<a id="interface-FixedToken"></a>

**`FixedToken`** · `packages/harness-bridge/src/tools/types.ts:31` · type · ×1 files · ×2 uses

```ts
export type FixedToken
```

<a id="interface-ThreadItemPart"></a>

**`ThreadItemPart`** · `packages/harness-bridge/src/tools/types.ts:79-84` · type · ×1 files · ×2 uses

```ts
export type ThreadItemPart
```

<a id="interface-Tool"></a>

**`Tool`** · `packages/harness-bridge/src/tools/types.ts:33-47` · type · ×1 files · ×3 uses

```ts
export type Tool
```

<a id="interface-ToolContext"></a>

**`ToolContext`** · `packages/harness-bridge/src/tools/types.ts:49-61` · type · ×1 files · ×2 uses

```ts
export type ToolContext
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `packages/harness-bridge/src/tools/types.ts:63-71` · type · ×1 files · ×3 uses

```ts
export type ToolResult
```

<a id="interface-ToolServerOptions"></a>

**`ToolServerOptions`** · `packages/harness-bridge/src/tools/types.ts:10-29` · type · ×1 files · ×2 uses

```ts
export type ToolServerOptions
```

<a id="interface-UiOnlyPart"></a>

**`UiOnlyPart`** · `packages/harness-bridge/src/tools/types.ts:86-98` · type · ×1 files · ×1 uses

```ts
export type UiOnlyPart
```

<a id="interface-WakeContext"></a>

**`WakeContext`** · `packages/harness-bridge/src/tools/types.ts:104` · type · ×1 files · ×1 uses

```ts
export type WakeContext
```

A wake whose agent gets more than the line its user sees: `text` whole, `summary` a wake line. `react: false` starts
no turn on an idle session, unless its harness cannot take context while idle.

<a id="interface-ToolImage"></a>

**`ToolImage`** · `packages/harness-bridge/src/tools/types.ts:73-77` · type · ×0 files · ×0 uses

```ts
export type ToolImage
```
