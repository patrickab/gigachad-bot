# `packages/agent-factory/src/agents/scout-test-kit.ts`

Scouts without a run, for tests of what others make of a scout's record: a real one starts a runner, a pi-slot's host…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportScout`](#interface-reportScout) | function | ×0 | ×0 | Ends the scout in `dir` as done with `report`, once its starter has written its record. | `packages/agent-factory/src/agents/scout-test-kit.ts:25-29` |
| [`startIdleScouts`](#interface-startIdleScouts) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/scout-test-kit.ts:15-22` |

<a id="interface-reportScout"></a>

**`reportScout`** · `packages/agent-factory/src/agents/scout-test-kit.ts:25-29` · function · ×0 files · ×0 uses

```ts
export async function reportScout(dir: string, report: string): Promise<void>
```

Ends the scout in `dir` as done with `report`, once its starter has written its record.

<a id="interface-startIdleScouts"></a>

**`startIdleScouts`** · `packages/agent-factory/src/agents/scout-test-kit.ts:15-22` · function · ×0 files · ×0 uses

```ts
export function startIdleScouts(): () => void
```
