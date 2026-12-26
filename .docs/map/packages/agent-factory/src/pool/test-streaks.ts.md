# `packages/agent-factory/src/pool/test-streaks.ts`

Which tests a task is stuck on (contract test-runs): run again and again, slowly, without a pass.

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](core-budget.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StuckTest`](#interface-StuckTest) | type | ×4 | ×6 | A test one task runs again and again without a pass. | `packages/agent-factory/src/pool/test-streaks.ts:12` |
| [`stuckTestKey`](#interface-stuckTestKey) | function | ×3 | ×3 | The key of one report of a streak; the next report of the same streak has another. | `packages/agent-factory/src/pool/test-streaks.ts:41-44` |
| [`stuckTests`](#interface-stuckTests) | function | ×3 | ×3 | The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test. | `packages/agent-factory/src/pool/test-streaks.ts:17-38` |
| [`SLOW_RUN_MS`](#interface-SLOW_RUN_MS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-streaks.ts:9` |
| [`STUCK_RUNS`](#interface-STUCK_RUNS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-streaks.ts:8` |

<a id="interface-StuckTest"></a>

**`StuckTest`** · `packages/agent-factory/src/pool/test-streaks.ts:12` · type · ×4 files · ×6 uses

```ts
export type StuckTest
```

A test one task runs again and again without a pass.

<a id="interface-stuckTestKey"></a>

**`stuckTestKey`** · `packages/agent-factory/src/pool/test-streaks.ts:41-44` · function · ×3 files · ×3 uses

```ts
export function stuckTestKey(stuck: StuckTest): string
```

The key of one report of a streak; the next report of the same streak has another.

<a id="interface-stuckTests"></a>

**`stuckTests`** · `packages/agent-factory/src/pool/test-streaks.ts:17-38` · function · ×3 files · ×3 uses

```ts
export function stuckTests(commands: readonly CommandFact[]): StuckTest[]
```

The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test.

<a id="interface-SLOW_RUN_MS"></a>

**`SLOW_RUN_MS`** · `packages/agent-factory/src/pool/test-streaks.ts:9` · constant · ×0 files · ×0 uses

```ts
export const SLOW_RUN_MS
```

<a id="interface-STUCK_RUNS"></a>

**`STUCK_RUNS`** · `packages/agent-factory/src/pool/test-streaks.ts:8` · constant · ×0 files · ×0 uses

```ts
export const STUCK_RUNS
```
