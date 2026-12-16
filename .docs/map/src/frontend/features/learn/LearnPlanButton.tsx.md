# `src/frontend/features/learn/LearnPlanButton.tsx`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/learn/useLearnPanels.ts`](useLearnPanels.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/learn/LazyLearn.ts`](LazyLearn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnPlanButton`](#interface-LearnPlanButton) | function | ×0 | ×0 | Top bar button opening LearnHarness's Plan popup for the session `view` shows, like its hidden title bar's PLAN chip.… | `src/frontend/features/learn/LearnPlanButton.tsx:9-23` |

<a id="interface-LearnPlanButton"></a>

**`LearnPlanButton`** · `src/frontend/features/learn/LearnPlanButton.tsx:9-23` · function · ×0 files · ×0 uses

```tsx
export function LearnPlanButton({ view }: { view: LearnView })
```

Top bar button opening LearnHarness's Plan popup for the session `view` shows, like its hidden title bar's PLAN chip. Only a session with a plan has one.
