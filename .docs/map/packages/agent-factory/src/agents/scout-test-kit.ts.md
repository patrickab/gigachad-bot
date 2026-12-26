# `packages/agent-factory/src/agents/scout-test-kit.ts`

Test helper that fakes scouts, the factory's read-only exploring agents, without starting a real agent

A real scout starts several processes and costs about 2 s of CPU time. Tests of code that only reads a scout's record use this instead: the scout stays queued until the test ends it with a report of its choice.

Consumes:
- The replaceable runner path of the scout job
- The shared test kit's scratch folder and polling

Provides:
- Scouts whose runner holds its lock and does nothing
- A scout ended as done with a given report, as a real runner would leave it

Invariants:
- The undo that starting idle scouts answers must be called, else each later scout of the process gets the idle runner

Facts:
- Reporting waits for the scout's record first: its starter may not have written it yet

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportScout`](#interface-reportScout) | function | ×0 | ×0 | Ends the scout in `dir` as done with `report`, once its starter has written its record. | `packages/agent-factory/src/agents/scout-test-kit.ts:26-30` |
| [`startIdleScouts`](#interface-startIdleScouts) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/scout-test-kit.ts:16-23` |

<a id="interface-reportScout"></a>

**`reportScout`** · `packages/agent-factory/src/agents/scout-test-kit.ts:26-30` · function · ×0 files · ×0 uses

```ts
export async function reportScout(dir: string, report: string): Promise<void>
```

Ends the scout in `dir` as done with `report`, once its starter has written its record.

<a id="interface-startIdleScouts"></a>

**`startIdleScouts`** · `packages/agent-factory/src/agents/scout-test-kit.ts:16-23` · function · ×0 files · ×0 uses

```ts
export function startIdleScouts(): () => void
```
