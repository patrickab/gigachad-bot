# `src/frontend/lib/domain/factoryAnswers.ts`

Checks the agent factory's answers before views use them, turning an unknown shape into one problem line.

The factory is released apart from this frontend, so an answer can be newer or older than the code reading it, and a changed shape would otherwise crash the rendering. It compares the answer's version first, then walks the value against a table of expected fields.

Consumes:
- The factory's published answer types and its lists of roles, gate kinds, context parts, runtime parts, provider event kinds and wave list parts
- The brainstorm and factory type aliases of the domain

Provides:
- For each supported action either the typed answer or a readable problem naming the field; it never throws
- The highest answer version this frontend understands, per action
- The `insights` type views read

Invariants:
- Every check table is typed after its answer type, so a field added to the type fails the type check until the table names it
- Only the kind of a value is checked: an unknown enumeration value passes, so views must tolerate it
- Unknown keys are ignored, and an unknown variant of a `kind` union is accepted
- Of a wave list read with `parts` each named part must be there; read without, every part of the factory's full list but `workspaces`, which no view reads

Facts:
- The tables of `waves.list`, `brainstorm.get`, `brainstorm.details`, `plans.get` and `insights` require `version`; the version comparison itself lets an absent one pass
- A wave list part that was not asked for may be absent, but is checked when it is there
- A field the factory may leave out must be marked optional: absent and null differ, and null fails a field that is not nullable
- A `waves.list` answer also has its nested brainstorm's version checked
- Of `brainstorm.get` item fields only id, seq, at and by are required, since an item written before a field existed lacks it
- The answer handed back is the value itself, not a cleaned copy

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](../../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/panel/InsightHandOvers.tsx`](../../features/factory/panel/InsightHandOvers.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/mapAgentView.ts`](../../features/factory/panel/mapAgentView.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/lib/client/state/brainstormReader.ts`](../client/state/brainstormReader.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../client/state/factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseFactoryAnswer`](#interface-parseFactoryAnswer) | function | ×6 | ×6 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:894-899` |
| [`FactoryAnswers`](#interface-FactoryAnswers) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/factoryAnswers.ts:18-22` |
| [`FactoryInsights`](#interface-FactoryInsights) | type | ×2 | ×6 |  | `src/frontend/lib/domain/factoryAnswers.ts:17` |
| [`FactoryAnswerAction`](#interface-FactoryAnswerAction) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:15-16` |
| [`KNOWN_ANSWER_VERSIONS`](#interface-KNOWN_ANSWER_VERSIONS) | constant | ×0 | ×0 | The answer version this frontend understands, per action. | `src/frontend/lib/domain/factoryAnswers.ts:24-27` |
| [`ParsedAnswer`](#interface-ParsedAnswer) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:28` |

<a id="interface-parseFactoryAnswer"></a>

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:894-899` · function · ×6 files · ×6 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts?: readonly WavesListPart[]): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

<a id="interface-FactoryAnswers"></a>

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:18-22` · interface · ×3 files · ×3 uses

```ts
export interface FactoryAnswers
```

<a id="interface-FactoryInsights"></a>

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:17` · type · ×2 files · ×6 uses

```ts
export type FactoryInsights
```

<a id="interface-FactoryAnswerAction"></a>

**`FactoryAnswerAction`** · `src/frontend/lib/domain/factoryAnswers.ts:15-16` · type · ×0 files · ×0 uses

```ts
export type FactoryAnswerAction
```

<a id="interface-KNOWN_ANSWER_VERSIONS"></a>

**`KNOWN_ANSWER_VERSIONS`** · `src/frontend/lib/domain/factoryAnswers.ts:24-27` · constant · ×0 files · ×0 uses

```ts
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number>
```

The answer version this frontend understands, per action.

<a id="interface-ParsedAnswer"></a>

**`ParsedAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:28` · type · ×0 files · ×0 uses

```ts
export type ParsedAnswer<T>
```
