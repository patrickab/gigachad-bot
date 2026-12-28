# `src/frontend/features/factory/panel/InsightContext.tsx`

Analytics views of what fills each agent role's context and what orchestrating the work costs

Part of the factory's Analytics tab. It helps a person judge whether a role's context could use the model's cache better: tokens per agent with the cached share, what an agent is launched with, and which tools' results take up its input.

Consumes:
- The context, tool-input and overhead parts of the factory's insights answer
- The list of launch-context parts from the factory's answer types, which sets the segment order

Provides:
- Three stacked charts per role plus the orchestration overhead figures, placed by the surrounding analytics view

Invariants:
- A null figure reads "not recorded", never zero
- The only computation is adding up tool tokens: the tools beyond the first three into one "other" segment, and all of a role's tools into its total

Facts:
- The "other" segment has a key no tool can have, so a tool named `other` keeps its own segment
- The first three tools are taken in the answer's order, not sorted here
- A role's tool-input total is the sum of the tools the answer lists for it: the code relies on the answer listing every tool
- The overhead figures cover orchestrators, architects and scouts, and draw even when no role has context figures

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextViews`](#interface-ContextViews) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightContext.tsx:32-58` |

<a id="interface-ContextViews"></a>

**`ContextViews`** · `src/frontend/features/factory/panel/InsightContext.tsx:32-58` · function · ×1 files · ×1 uses

```tsx
export function ContextViews({ context, toolInput, overhead, isAllWaves }: ContextViewsProps): ReactNode
```
