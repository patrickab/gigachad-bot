# `packages/agent-factory/src/stats/message-rows.ts`

The messages of `figures.export`: one row per message the factory's pools still store, without what it says.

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
