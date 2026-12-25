# `packages/memory-store/ts/repo_map/scouting/report-block.ts`

The JSON block a scout ends its report with: the rules that ask for it, and the readers of the block and its values.

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](../checks/verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REPORT_SHAPE_RULES`](#interface-REPORT_SHAPE_RULES) | constant | ×4 | ×5 | Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:13-18` |
| [`lastJsonBlock`](#interface-lastJsonBlock) | function | ×4 | ×4 | The parsed block; throws an Error saying what is wrong with it. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:21-28` |
| [`listAt`](#interface-listAt) | function | ×4 | ×9 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:44-47` |
| [`objectAt`](#interface-objectAt) | function | ×4 | ×11 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:38-42` |
| [`textAt`](#interface-textAt) | function | ×3 | ×11 | Refuses a blank text. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:50-54` |
| [`choiceAt`](#interface-choiceAt) | function | ×2 | ×6 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:56-60` |
| [`wrongValue`](#interface-wrongValue) | constant | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:62-63` |

<a id="interface-REPORT_SHAPE_RULES"></a>

**`REPORT_SHAPE_RULES`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:13-18` · constant · ×4 files · ×5 uses

```ts
export const REPORT_SHAPE_RULES: readonly string[]
```

Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them.

<a id="interface-lastJsonBlock"></a>

**`lastJsonBlock`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:21-28` · function · ×4 files · ×4 uses

```ts
export function lastJsonBlock(report: string): unknown
```

The parsed block; throws an Error saying what is wrong with it.

<a id="interface-listAt"></a>

**`listAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:44-47` · function · ×4 files · ×9 uses

```ts
export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[]
```

<a id="interface-objectAt"></a>

**`objectAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:38-42` · function · ×4 files · ×11 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

<a id="interface-textAt"></a>

**`textAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:50-54` · function · ×3 files · ×11 uses

```ts
export function textAt(value: unknown, place: string): string
```

Refuses a blank text.

<a id="interface-choiceAt"></a>

**`choiceAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:56-60` · function · ×2 files · ×6 uses

```ts
export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice
```

<a id="interface-wrongValue"></a>

**`wrongValue`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:62-63` · constant · ×1 files · ×2 uses

```ts
export const wrongValue
```
