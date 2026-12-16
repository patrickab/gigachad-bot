# `src/frontend/features/learn/LearnModel.tsx`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)
- [`src/frontend/features/learn/model.ts`](model.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../settings/ReasoningSelector.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)

## Imported by

- [`src/frontend/features/learn/LazyLearn.ts`](LazyLearn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnModelSelector`](#interface-LearnModelSelector) | function | ×0 | ×0 | gigachad's model selector for a learn tab, offering only what LearnHarness serves (by Pi gateway id). | `src/frontend/features/learn/LearnModel.tsx:55-80` |
| [`LearnReasoningSelector`](#interface-LearnReasoningSelector) | function | ×0 | ×0 | gigachad's reasoning selector for a learn tab: the model's thinking levels, applied through the frame. A session's… | `src/frontend/features/learn/LearnModel.tsx:83-94` |

<a id="interface-LearnModelSelector"></a>

**`LearnModelSelector`** · `src/frontend/features/learn/LearnModel.tsx:55-80` · function · ×0 files · ×0 uses

```tsx
export function LearnModelSelector({ view, models, ...dropdown }: { view: LearnView } & Omit<DropdownProps, "selectedModel" | "onSelect" | "pickModels">)
```

gigachad's model selector for a learn tab, offering only what LearnHarness serves (by Pi gateway id).

- Home and new session: the pick moves LearnHarness's strong tier, the model new sessions start with
- Session: a read-only pill, or the selector again when its model is no longer served
- Opens when LearnHarness asks for its model menu (`model-open`: ⌘K in the frame, the send guard)
- Manage models edits the full catalog: only the pick list is narrowed to the served models

<a id="interface-LearnReasoningSelector"></a>

**`LearnReasoningSelector`** · `src/frontend/features/learn/LearnModel.tsx:83-94` · function · ×0 files · ×0 uses

```tsx
export function LearnReasoningSelector({ view }: { view: LearnView })
```

gigachad's reasoning selector for a learn tab: the model's thinking levels, applied through the frame. A session's stays in its pill.
