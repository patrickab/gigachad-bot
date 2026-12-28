# `packages/agent-factory/src/pi/pool-tool.ts`

Registers the factory's `intercom` in a user's Pi session, a supervisor's or a coder's: the pool tool the factory's…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerPoolTool`](#interface-registerPoolTool) | function | ×3 | ×3 |  | `packages/agent-factory/src/pi/pool-tool.ts:30-50` |
| [`PoolToolAnswer`](#interface-PoolToolAnswer) | type | ×1 | ×2 | `endsRun`: Pi asks the model for nothing more, unless another call of the same answer goes on. | `packages/agent-factory/src/pi/pool-tool.ts:19` |
| [`PoolToolOptions`](#interface-PoolToolOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/pool-tool.ts:21-26` |

<a id="interface-registerPoolTool"></a>

**`registerPoolTool`** · `packages/agent-factory/src/pi/pool-tool.ts:30-50` · function · ×3 files · ×3 uses

```ts
export function registerPoolTool(pi: ExtensionAPI, options: PoolToolOptions = {}): void
```

<a id="interface-PoolToolAnswer"></a>

**`PoolToolAnswer`** · `packages/agent-factory/src/pi/pool-tool.ts:19` · type · ×1 files · ×2 uses

```ts
export type PoolToolAnswer
```

`endsRun`: Pi asks the model for nothing more, unless another call of the same answer goes on.

<a id="interface-PoolToolOptions"></a>

**`PoolToolOptions`** · `packages/agent-factory/src/pi/pool-tool.ts:21-26` · interface · ×0 files · ×0 uses

```ts
export interface PoolToolOptions
```
