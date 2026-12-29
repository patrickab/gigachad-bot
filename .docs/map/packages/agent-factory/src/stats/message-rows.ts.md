# `packages/agent-factory/src/stats/message-rows.ts`

Turns the messages between factory agents into export rows: who wrote whom and how long it took, without the text.

Consumes:
- The message traces the factory's pools still store
- Task ids by wave and task key, to name a coder's task

Provides:
- One row per message of the period with sender and recipient role and task, settle time and answer time

Facts:
- The pools keep a settled message for 30 days, so an export has to come more often than that
- An unsettled message is in every export; a settled one only when it was sent, settled or answered in the period
- An address that is no post is a session: a reviewer's in a wave pool, an architect's in an architect pool

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`messageRows`](#interface-messageRows) | function | ×1 | ×1 | The messages sent, settled or answered at or after `fromMs`, and all that are still undelivered. `taskIds`: by… | `packages/agent-factory/src/stats/message-rows.ts:16-20` |

<a id="interface-messageRows"></a>

**`messageRows`** · `packages/agent-factory/src/stats/message-rows.ts:16-20` · function · ×1 files · ×1 uses

```ts
export function messageRows(traces: readonly MessageTrace[], taskIds: ReadonlyMap<string, string>, fromMs: number): FiguresMessageRow[]
```

The messages sent, settled or answered at or after `fromMs`, and all that are still undelivered.
`taskIds`: by `<wave>/<key>`.
