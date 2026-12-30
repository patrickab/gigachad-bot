# `packages/agent-factory/src/actions/actions-map.ts`

Action that previews which parts of a repository's map an agent role gets, with token estimates

The repository map is the set of notes describing a codebase that agents receive at launch. The preview shows what is always in the launch context and what is added on demand per directory.

Consumes:
- The launch context's own rendering of the map

Provides:
- The map parts of the orchestrator's or the coder's view, with sums for always and on demand

Facts:
- Only two views exist, orchestrator and coder; the action's help names the coder's for documenter, reviewer and scout too, and has none for the architect
- Token counts are characters divided by four, not a tokenizer's
- An unreadable map answers no parts and a note instead of failing

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAP`](#interface-MAP) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-map.ts:9-31` |

<a id="interface-MAP"></a>

**`MAP`** · `packages/agent-factory/src/actions/actions-map.ts:9-31` · constant · ×0 files · ×0 uses

```ts
export const MAP
```
