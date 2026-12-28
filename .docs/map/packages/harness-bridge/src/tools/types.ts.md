# `packages/harness-bridge/src/tools/types.ts`

Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access.

The kit serves a consumer's tools to every agent thread, whatever harness runs it. These shapes are what a consumer writes its tools against, and what the role runner uses to give a session its tools.

Consumes:
- The engine contract and the `MessagePools` type; no engine adapter

Provides:
- The contract between a consumer's tools, the tool server and the code that starts sessions
- A second server type for the process that runs the server, which alone can name all its tools and a session's bound grant
- Two optional tool fields: a listing per thread (`listingFor`, given role and session, sync or async) and ordered calls within a thread (`inOrder`)
- A tool result of text and images, with optional structured data for the calling program

Invariants:
- A grant's token resolves to nothing until it is bound to a session

Facts:
- Structured result data goes out as MCP structured content; some harnesses give it to their model instead of the text
- `listingFor` gets an undefined session for a fixed token
- A tool's input schema is only shown to the harness; the kit does not check input against it, so the tool must
- A tool's context stays usable after the call returned, for work that goes on in the background
- A tool wakes its session with one line only; a wake with a whole text goes through the server
- A wake with a whole text has no de-duplication key: the factory sends a keyed one to the engine itself
- Status lines and notices never appear in an engine transcript: the consumer gets them through its callback
- The server's name must match the server name a role file uses
- Message pools given as an option belong to that one server

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](../messagePools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/tool.ts`](../messagePools/tool.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](../messagePools/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)
- [`packages/harness-bridge/src/tools/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](mcp.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Tool`](#interface-Tool) | type | ×3 | ×6 |  | `packages/harness-bridge/src/tools/types.ts:29-44` |
| [`ToolGrant`](#interface-ToolGrant) | type | ×2 | ×4 |  | `packages/harness-bridge/src/tools/types.ts:122-129` |
| [`ToolResult`](#interface-ToolResult) | type | ×2 | ×3 |  | `packages/harness-bridge/src/tools/types.ts:61-69` |
| [`ToolServer`](#interface-ToolServer) | interface | ×2 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:90-105` |
| [`FixedToken`](#interface-FixedToken) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:27` |
| [`RunningToolServer`](#interface-RunningToolServer) | interface | ×1 | ×1 | What only the process that runs the server can answer; a `ToolServer` may be a handle on another process. | `packages/harness-bridge/src/tools/types.ts:108-113` |
| [`ThreadItemPart`](#interface-ThreadItemPart) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:77-82` |
| [`ToolContext`](#interface-ToolContext) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:48-59` |
| [`ToolServerOptions`](#interface-ToolServerOptions) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:6-25` |
| [`WakeContext`](#interface-WakeContext) | type | ×1 | ×1 | A wake whose agent gets more than the line its user sees: `text` whole, `summary` a wake line. `react: false` starts no… | `packages/harness-bridge/src/tools/types.ts:88` |
| [`BoundGrant`](#interface-BoundGrant) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/types.ts:115-120` |
| [`ToolImage`](#interface-ToolImage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/types.ts:71-75` |
| [`ToolListing`](#interface-ToolListing) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/types.ts:46` |

<a id="interface-Tool"></a>

**`Tool`** · `packages/harness-bridge/src/tools/types.ts:29-44` · type · ×3 files · ×6 uses

```ts
export type Tool
```

<a id="interface-ToolGrant"></a>

**`ToolGrant`** · `packages/harness-bridge/src/tools/types.ts:122-129` · type · ×2 files · ×4 uses

```ts
export type ToolGrant
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `packages/harness-bridge/src/tools/types.ts:61-69` · type · ×2 files · ×3 uses

```ts
export type ToolResult
```

<a id="interface-ToolServer"></a>

**`ToolServer`** · `packages/harness-bridge/src/tools/types.ts:90-105` · interface · ×2 files · ×2 uses

```ts
export interface ToolServer
```

<a id="interface-FixedToken"></a>

**`FixedToken`** · `packages/harness-bridge/src/tools/types.ts:27` · type · ×1 files · ×2 uses

```ts
export type FixedToken
```

<a id="interface-RunningToolServer"></a>

**`RunningToolServer`** · `packages/harness-bridge/src/tools/types.ts:108-113` · interface · ×1 files · ×1 uses

```ts
export interface RunningToolServer extends ToolServer
```

What only the process that runs the server can answer; a `ToolServer` may be a handle on another process.

<a id="interface-ThreadItemPart"></a>

**`ThreadItemPart`** · `packages/harness-bridge/src/tools/types.ts:77-82` · type · ×1 files · ×2 uses

```ts
export type ThreadItemPart
```

<a id="interface-ToolContext"></a>

**`ToolContext`** · `packages/harness-bridge/src/tools/types.ts:48-59` · type · ×1 files · ×2 uses

```ts
export type ToolContext
```

<a id="interface-ToolServerOptions"></a>

**`ToolServerOptions`** · `packages/harness-bridge/src/tools/types.ts:6-25` · type · ×1 files · ×2 uses

```ts
export type ToolServerOptions
```

<a id="interface-WakeContext"></a>

**`WakeContext`** · `packages/harness-bridge/src/tools/types.ts:88` · type · ×1 files · ×1 uses

```ts
export type WakeContext
```

A wake whose agent gets more than the line its user sees: `text` whole, `summary` a wake line. `react: false` starts
no turn on an idle session, unless its harness cannot take context while idle.

<a id="interface-BoundGrant"></a>

**`BoundGrant`** · `packages/harness-bridge/src/tools/types.ts:115-120` · type · ×0 files · ×0 uses

```ts
export type BoundGrant
```

<a id="interface-ToolImage"></a>

**`ToolImage`** · `packages/harness-bridge/src/tools/types.ts:71-75` · type · ×0 files · ×0 uses

```ts
export type ToolImage
```

<a id="interface-ToolListing"></a>

**`ToolListing`** · `packages/harness-bridge/src/tools/types.ts:46` · type · ×0 files · ×0 uses

```ts
export type ToolListing
```
