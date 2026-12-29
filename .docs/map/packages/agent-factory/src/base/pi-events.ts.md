# `packages/agent-factory/src/base/pi-events.ts`

The events of an agent's run in Pi's shapes, and what they say of the run's answers.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEvent`](#interface-PiEvent) | type | ×6 | ×22 | One object of an agent's event stream. | `packages/agent-factory/src/base/pi-events.ts:9` |
| [`isAssistantEnd`](#interface-isAssistantEnd) | constant | ×4 | ×4 |  | `packages/agent-factory/src/base/pi-events.ts:13` |
| [`rateLimitError`](#interface-rateLimitError) | function | ×2 | ×2 | The provider's rate-limit error that ended the run, null when it did not end on one. | `packages/agent-factory/src/base/pi-events.ts:23-26` |
| [`RATE_LIMIT_PATTERN`](#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/pi-events.ts:11` |

<a id="interface-PiEvent"></a>

**`PiEvent`** · `packages/agent-factory/src/base/pi-events.ts:9` · type · ×6 files · ×22 uses

```ts
export type PiEvent
```

One object of an agent's event stream.

<a id="interface-isAssistantEnd"></a>

**`isAssistantEnd`** · `packages/agent-factory/src/base/pi-events.ts:13` · constant · ×4 files · ×4 uses

```ts
export const isAssistantEnd
```

<a id="interface-rateLimitError"></a>

**`rateLimitError`** · `packages/agent-factory/src/base/pi-events.ts:23-26` · function · ×2 files · ×2 uses

```ts
export function rateLimitError(events: readonly PiEvent[]): string | null
```

The provider's rate-limit error that ended the run, null when it did not end on one.

<a id="interface-RATE_LIMIT_PATTERN"></a>

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/base/pi-events.ts:11` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```
