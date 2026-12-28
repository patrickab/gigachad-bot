# `src/frontend/lib/domain/factoryAnswers.ts`

Checks the agent factory's answers before views use them, turning an unknown shape into one problem line

The factory is released separately from this frontend, so an answer can be newer or older than the code reading it. The hooks and tabs that read an answer of a supported action, or a stored copy of one, pass it through this parser first; without it a changed shape would crash the rendering. Answers of other actions, such as `waves.get`, `tasks.get` and `tasks.timeline`, are read unchecked. It compares the version first, then walks the value against a table of expected fields.

Consumes:
- The factory release's published answer types and its lists of roles, gate kinds, context parts and wave list parts
- The brainstorm record fields and the factory type aliases of this folder

Provides:
- For each supported action either the typed answer or a readable problem naming the field; it never throws
- The highest answer version this frontend understands, per action
- The `insights` type views read, in which what an older release leaves out is optional

Invariants:
- Every check table is typed after its answer type: a key added to the committed type copy fails the type check until the table names it
- Only the kind of a value is checked: an unknown value of an enumeration passes, so views must tolerate it
- Unknown keys are ignored and an unknown variant of a `kind` union is accepted
- Of a wave list read with `parts` each part asked for must be there; read without, every part of the full answer but the workspaces, which no view reads

Facts:
- A wave list part that was not asked for may be absent, but is checked when it is there
- Unlike the rest of the domain types, this file imports runtime lists from the factory answers package, not only types
- A field the factory may leave out must be marked optional: absent and null are different, and null fails an optional field that is not nullable
- The `standstills` of `insights` are optional here although the published type requires them: an older factory release sends none
- A `waves.list` answer also has its nested brainstorm's version checked
- The tree row table refers to itself through a getter; a plain property would read it before it exists
- For `tasks.list` only the fields of a listed task's row are checked, so an older factory's answer passes
- A slim `brainstorm.get` answer passes the same check as a whole one: `settledPlans` and every item field but the meta are optional
- A record by id (settled plans, details, provider counts) is checked value by value, whatever its keys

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
| [`parseFactoryAnswer`](#interface-parseFactoryAnswer) | function | ×6 | ×6 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:933-938` |
| [`FactoryAnswers`](#interface-FactoryAnswers) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/factoryAnswers.ts:19-23` |
| [`FactoryInsights`](#interface-FactoryInsights) | type | ×2 | ×6 | The `insights` answer; `standstills` is absent from an older factory, which the published type does not say. | `src/frontend/lib/domain/factoryAnswers.ts:18` |
| [`FactoryAnswerAction`](#interface-FactoryAnswerAction) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:15-16` |
| [`KNOWN_ANSWER_VERSIONS`](#interface-KNOWN_ANSWER_VERSIONS) | constant | ×0 | ×0 | The answer version this frontend understands, per action. | `src/frontend/lib/domain/factoryAnswers.ts:25-28` |
| [`ParsedAnswer`](#interface-ParsedAnswer) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:29` |

<a id="interface-parseFactoryAnswer"></a>

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:933-938` · function · ×6 files · ×6 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts?: readonly WavesListPart[]): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

<a id="interface-FactoryAnswers"></a>

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:19-23` · interface · ×3 files · ×3 uses

```ts
export interface FactoryAnswers
```

<a id="interface-FactoryInsights"></a>

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:18` · type · ×2 files · ×6 uses

```ts
export type FactoryInsights
```

The `insights` answer; `standstills` is absent from an older factory, which the published type does not say.

<a id="interface-FactoryAnswerAction"></a>

**`FactoryAnswerAction`** · `src/frontend/lib/domain/factoryAnswers.ts:15-16` · type · ×0 files · ×0 uses

```ts
export type FactoryAnswerAction
```

<a id="interface-KNOWN_ANSWER_VERSIONS"></a>

**`KNOWN_ANSWER_VERSIONS`** · `src/frontend/lib/domain/factoryAnswers.ts:25-28` · constant · ×0 files · ×0 uses

```ts
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number>
```

The answer version this frontend understands, per action.

<a id="interface-ParsedAnswer"></a>

**`ParsedAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:29` · type · ×0 files · ×0 uses

```ts
export type ParsedAnswer<T>
```
