# `src/frontend/features/settings/ReasoningSelector.tsx`

The reasoning effort selector and the levels each model accepts.

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/learn/LearnModel.tsx`](../learn/LearnModel.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReasoningSelector`](#interface-ReasoningSelector) | function | ×3 | ×3 |  | `src/frontend/features/settings/ReasoningSelector.tsx:44-60` |
| [`effectiveReasoningEffort`](#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:38-42` |
| [`useReasoningLevels`](#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:28-30` |

<a id="interface-ReasoningSelector"></a>

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:44-60` · function · ×3 files · ×3 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
```

<a id="interface-effectiveReasoningEffort"></a>

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:38-42` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks (e.g. `xhigh`) -> `medium`, which every reasoning model offers
 - Levels still loading -> stored effort, the backend drops unsupported params

<a id="interface-useReasoningLevels"></a>

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:28-30` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.
