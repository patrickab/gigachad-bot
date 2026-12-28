# `packages/memory-store/ts/repo_map/scouting/report-block.ts`

Reads the JSON block a map scout ends its report with and checks the values in it.

The check, workflow and decoupling passes get structured results from scouts this way.

Consumes:
- A scout's report as text

Provides:
- The rules that ask a scout for the block
- The parsed last fenced `json` block, and value readers that throw an error naming the place, so a retry can be told the fault

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](../checks/verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REPORT_SHAPE_RULES`](#interface-REPORT_SHAPE_RULES) | constant | ×3 | ×4 | Task lines that ask for a report `lastJsonBlock` reads; the form of the block follows them. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:9-14` |
| [`lastJsonBlock`](#interface-lastJsonBlock) | function | ×3 | ×3 | Parses the last fenced `json` block, since a scout may show other blocks before it. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:17-24` |
| [`listAt`](#interface-listAt) | function | ×3 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:40-43` |
| [`objectAt`](#interface-objectAt) | function | ×3 | ×9 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:34-38` |
| [`textAt`](#interface-textAt) | function | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:45-49` |
| [`choiceAt`](#interface-choiceAt) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:51-55` |
| [`wrongValue`](#interface-wrongValue) | constant | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:57-58` |

<a id="interface-REPORT_SHAPE_RULES"></a>

**`REPORT_SHAPE_RULES`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:9-14` · constant · ×3 files · ×4 uses

```ts
export const REPORT_SHAPE_RULES: readonly string[]
```

Task lines that ask for a report `lastJsonBlock` reads; the form of the block follows them.

<a id="interface-lastJsonBlock"></a>

**`lastJsonBlock`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:17-24` · function · ×3 files · ×3 uses

```ts
export function lastJsonBlock(report: string): unknown
```

Parses the last fenced `json` block, since a scout may show other blocks before it.

<a id="interface-listAt"></a>

**`listAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:40-43` · function · ×3 files · ×8 uses

```ts
export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[]
```

<a id="interface-objectAt"></a>

**`objectAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:34-38` · function · ×3 files · ×9 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

<a id="interface-textAt"></a>

**`textAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:45-49` · function · ×2 files · ×8 uses

```ts
export function textAt(value: unknown, place: string): string
```

<a id="interface-choiceAt"></a>

**`choiceAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:51-55` · function · ×1 files · ×2 uses

```ts
export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice
```

<a id="interface-wrongValue"></a>

**`wrongValue`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:57-58` · constant · ×1 files · ×2 uses

```ts
export const wrongValue
```
