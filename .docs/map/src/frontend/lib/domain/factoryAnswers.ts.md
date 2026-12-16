# `src/frontend/lib/domain/factoryAnswers.ts`

The one parser of the factory answers `waves.list`, `brainstorm.get`, `plans.get`, `insights`, `release.status`,…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](../../features/factory/AgentWindow.tsx.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](../../features/pi/WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/mapAgentView.ts`](../../features/pi/mapAgentView.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../../features/pi/useSessionWaves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseFactoryAnswer`](#interface-parseFactoryAnswer) | function | ×8 | ×10 | Checks a factory answer against the types this frontend knows; never throws. | `src/frontend/lib/domain/factoryAnswers.ts:709-713` |
| [`FactoryAnswerAction`](#interface-FactoryAnswerAction) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:23-24` |
| [`FactoryAnswers`](#interface-FactoryAnswers) | interface | ×0 | ×0 | What each action's parser returns. | `src/frontend/lib/domain/factoryAnswers.ts:26-29` |
| [`KNOWN_ANSWER_VERSIONS`](#interface-KNOWN_ANSWER_VERSIONS) | constant | ×0 | ×0 | The answer version this frontend understands, per action. | `src/frontend/lib/domain/factoryAnswers.ts:31-33` |
| [`ParsedAnswer`](#interface-ParsedAnswer) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factoryAnswers.ts:34` |

<a id="interface-parseFactoryAnswer"></a>

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:709-713` · function · ×8 files · ×10 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws.

<a id="interface-FactoryAnswerAction"></a>

**`FactoryAnswerAction`** · `src/frontend/lib/domain/factoryAnswers.ts:23-24` · type · ×0 files · ×0 uses

```ts
export type FactoryAnswerAction
```

<a id="interface-FactoryAnswers"></a>

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:26-29` · interface · ×0 files · ×0 uses

```ts
export interface FactoryAnswers
```

What each action's parser returns.

<a id="interface-KNOWN_ANSWER_VERSIONS"></a>

**`KNOWN_ANSWER_VERSIONS`** · `src/frontend/lib/domain/factoryAnswers.ts:31-33` · constant · ×0 files · ×0 uses

```ts
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number>
```

The answer version this frontend understands, per action.

<a id="interface-ParsedAnswer"></a>

**`ParsedAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:34` · type · ×0 files · ×0 uses

```ts
export type ParsedAnswer<T>
```
