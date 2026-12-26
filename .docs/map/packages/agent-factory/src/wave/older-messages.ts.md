# `packages/agent-factory/src/wave/older-messages.ts`

The switch to the message pools for a wave whose live runner is of a release without them (contract pools-build, "Older…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handOverToOlderRunner`](#interface-handOverToOlderRunner) | function | ×1 | ×2 | Hands the messages waiting for the wave's orchestrator to a live runner of an older release; answers whether it did:… | `packages/agent-factory/src/wave/older-messages.ts:30-44` |
| [`handedOverMessageIds`](#interface-handedOverMessageIds) | function | ×1 | ×1 | Ids of the pool messages the log holds as `message` events. | `packages/agent-factory/src/wave/older-messages.ts:25-27` |

<a id="interface-handOverToOlderRunner"></a>

**`handOverToOlderRunner`** · `packages/agent-factory/src/wave/older-messages.ts:30-44` · function · ×1 files · ×2 uses

```ts
export async function handOverToOlderRunner(wave: string): Promise<boolean>
```

Hands the messages waiting for the wave's orchestrator to a live runner of an older release; answers whether it did: the wave needs a poke then.

<a id="interface-handedOverMessageIds"></a>

**`handedOverMessageIds`** · `packages/agent-factory/src/wave/older-messages.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function handedOverMessageIds(events: readonly WaveEvent[]): Set<string>
```

Ids of the pool messages the log holds as `message` events.
