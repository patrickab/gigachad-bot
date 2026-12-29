# `src/frontend/features/factory/panel/InsightHandOvers.tsx`

Table on the factory's analytics page of how agents' result hand-overs went, per role

A hand-over is an agent's turn that delivers a result, either as text read as JSON or through a tool call.

Consumes:
- The hand-over counts of the `insights` answer, which may lack them

Provides:
- The roles that have recorded hand-overs, for the caller to decide whether to show the section, and their table

Invariants:
- A count the stored data cannot tell reads "unknown", never 0
- A path without turns gets no line

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HandOverTable`](#interface-HandOverTable) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightHandOvers.tsx:30-58` |
| [`recordedHandOvers`](#interface-recordedHandOvers) | function | ×1 | ×1 | The roles with recorded hand-overs, each with the paths it used; empty for an answer without `handOvers`. | `src/frontend/features/factory/panel/InsightHandOvers.tsx:20-24` |
| [`RoleHandOvers`](#interface-RoleHandOvers) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/InsightHandOvers.tsx:12` |

<a id="interface-HandOverTable"></a>

**`HandOverTable`** · `src/frontend/features/factory/panel/InsightHandOvers.tsx:30-58` · function · ×1 files · ×1 uses

```tsx
export function HandOverTable({ roles }: { roles: RoleHandOvers[] }): ReactNode
```

<a id="interface-recordedHandOvers"></a>

**`recordedHandOvers`** · `src/frontend/features/factory/panel/InsightHandOvers.tsx:20-24` · function · ×1 files · ×1 uses

```tsx
export function recordedHandOvers(handOvers: FactoryInsights["handOvers"]): RoleHandOvers[]
```

The roles with recorded hand-overs, each with the paths it used; empty for an answer without `handOvers`.

<a id="interface-RoleHandOvers"></a>

**`RoleHandOvers`** · `src/frontend/features/factory/panel/InsightHandOvers.tsx:12` · type · ×0 files · ×0 uses

```tsx
export type RoleHandOvers
```
