# `src/frontend/lib/domain/factoryAnswers.ts`

Checks the agent factory's answers before views use them, turning an unknown shape into one problem line.

The factory is released apart from this frontend, so an answer can be newer or older than the code reading it, and a changed shape would otherwise crash the rendering. It compares the answer's version first, then walks the value against tables of expected fields, generated from its `FactoryAnswers` interface.

Consumes:
- The generated check tables `lib/factory-answers/answer-tables.ts`
- The factory's published answer types and its list of wave list parts
- The brainstorm and factory type aliases of the domain

Provides:
- For each supported action either the typed answer or a readable problem naming the field; it never throws
- The `FactoryAnswers` interface naming every checked action and its type, from which the tables are generated
- The highest answer version this frontend understands, per action
- The `insights` type views read

Invariants:
- After a change to an answer type, here or in the factory, `scripts/sync-factory-answers.sh` has to regenerate the tables; its `--check` fails on a stale table
- Only the kind of a value is checked: an unknown enumeration value passes, so views must tolerate it
- Unknown keys are ignored, and an unknown variant of a `kind` union is accepted
- Of a wave list read with `parts` each named part must be there; read without, every part of the factory's full list but `workspaces`, which no view reads

Facts:
- The generator (`packages/agent-factory/scripts/generate-answer-tables.ts`) reads this file's `FactoryAnswers` by name and fails on a type it cannot say as a table
- A union of objects not told apart by `kind` is only checked to be an object
- The types of `waves.list`, `brainstorm.get`, `brainstorm.details`, `plans.get` and `insights` require `version`; the version comparison itself lets an absent one pass
- A wave list part that was not asked for may be absent, but is checked when it is there
- Absent and null differ: only an optional field of the type may be left out, and null fails a field whose type does not allow it
- A `waves.list` answer also has its nested brainstorm's version checked
- The answer handed back is the value itself, not a cleaned copy

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](factory.ts.md)
- [`src/frontend/lib/factory-answers/answer-tables.ts`](../factory-answers/answer-tables.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/InsightHandOvers.tsx`](../../features/factory/panel/InsightHandOvers.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/lib/client/state/brainstormReader.ts`](../client/state/brainstormReader.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../client/state/factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseFactoryAnswer`](#interface-parseFactoryAnswer) | function | ×3 | ×3 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:161-166` |
| [`FactoryAnswers`](#interface-FactoryAnswers) | interface | ×2 | ×3 | The checked answer of each action. `scripts/sync-factory-answers.sh` generates the check tables from it: run it after a… | `src/frontend/lib/domain/factoryAnswers.ts:12-25` |
| [`FactoryInsights`](#interface-FactoryInsights) | type | ×2 | ×6 |  | `src/frontend/lib/domain/factoryAnswers.ts:10` |
| [`FactoryAnswerAction`](#interface-FactoryAnswerAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factoryAnswers.ts:26` |
| [`KNOWN_ANSWER_VERSIONS`](#interface-KNOWN_ANSWER_VERSIONS) | constant | ×0 | ×0 | The answer version this frontend understands, per action. | `src/frontend/lib/domain/factoryAnswers.ts:28-31` |
| [`ParsedAnswer`](#interface-ParsedAnswer) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:32` |

<a id="interface-parseFactoryAnswer"></a>

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:161-166` · function · ×3 files · ×3 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts: readonly WavesListPart[] = WAVES_LIST_FULL_PARTS): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

<a id="interface-FactoryAnswers"></a>

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:12-25` · interface · ×2 files · ×3 uses

```ts
export interface FactoryAnswers
```

The checked answer of each action. `scripts/sync-factory-answers.sh` generates the check tables from it: run it after a change.

<a id="interface-FactoryInsights"></a>

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:10` · type · ×2 files · ×6 uses

```ts
export type FactoryInsights
```

<a id="interface-FactoryAnswerAction"></a>

**`FactoryAnswerAction`** · `src/frontend/lib/domain/factoryAnswers.ts:26` · type · ×1 files · ×1 uses

```ts
export type FactoryAnswerAction
```

<a id="interface-KNOWN_ANSWER_VERSIONS"></a>

**`KNOWN_ANSWER_VERSIONS`** · `src/frontend/lib/domain/factoryAnswers.ts:28-31` · constant · ×0 files · ×0 uses

```ts
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number>
```

The answer version this frontend understands, per action.

<a id="interface-ParsedAnswer"></a>

**`ParsedAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:32` · type · ×0 files · ×0 uses

```ts
export type ParsedAnswer<T>
```
