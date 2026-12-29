# `packages/harness-bridge/src/messagePools/tool.ts`

The one tool through which agents use their pools.

Consumes:
- The pool owner, the message store and the delivery's `post`

Provides:
- The actions list, send, ask, reply and read, and the listing alone for a program without a tool server

Invariants:
- The sender is the seat of the calling session: no input names it
- No action waits for an answer
- It writes only through `post`, and every refusal says what to do instead

Facts:
- The tool's description and texts are all an agent knows about pools

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/agentText.ts`](agentText.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createPoolTool`](#interface-createPoolTool) | function | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/tool.ts:61-72` |
| [`poolToolListing`](#interface-poolToolListing) | function | ×1 | ×0 | Name, description and input schema of the pool tool, for a program that offers it without a tool server. | `packages/harness-bridge/src/messagePools/tool.ts:57-59` |

<a id="interface-createPoolTool"></a>

**`createPoolTool`** · `packages/harness-bridge/src/messagePools/tool.ts:61-72` · function · ×1 files · ×1 uses

```ts
export function createPoolTool(options: PoolToolOptions): PoolTool
```

<a id="interface-poolToolListing"></a>

**`poolToolListing`** · `packages/harness-bridge/src/messagePools/tool.ts:57-59` · function · ×1 files · ×0 uses

```ts
export function poolToolListing(name: string): Pick<Tool, "name" | "description" | "inputSchema">
```

Name, description and input schema of the pool tool, for a program that offers it without a tool server.
