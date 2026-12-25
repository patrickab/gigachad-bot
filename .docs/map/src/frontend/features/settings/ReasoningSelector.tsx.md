# `src/frontend/features/settings/ReasoningSelector.tsx`

The control for how much a model should reason, and the rule for which effort level a model actually gets.

Models accept different effort levels. This keeps the user's stored choice untouched and derives the level to use for the current model, so the choice survives switching models.

Consumes:
- The backend's list of reasoning levels per model

Provides:
- The effort to send for a model: `none` when the backend lists no levels for it (it cannot reason, or the gateway is down or lacks it)
- For a model that lacks the stored level: `medium` if offered, else the next higher offered level, else the next lower one
- No control at all for a model without listed levels or whose levels are still loading

Invariants:
- The fallback order must match how the gateway's Pi adapter clamps `medium`; otherwise the level shown differs from the one the model runs at

Facts:
- The listed levels can lack `medium`: DeepSeek and Z.ai models offer only levels such as off, high and max
- The fallback starts from `medium`, not from the stored level: a stored `xhigh` becomes `medium`, not `high`, on a model that offers both
- While levels load, the stored effort is used as it is; the backend passes it on, and the gateway's Pi adapter clamps it to a level the model supports
- The level `none` is shown to the user as "off"

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReasoningSelector`](#interface-ReasoningSelector) | function | ×2 | ×2 |  | `src/frontend/features/settings/ReasoningSelector.tsx:49-65` |
| [`effectiveReasoningEffort`](#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:42-47` |
| [`useReasoningLevels`](#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:32-34` |

<a id="interface-ReasoningSelector"></a>

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:49-65` · function · ×2 files · ×2 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
```

<a id="interface-effectiveReasoningEffort"></a>

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:42-47` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks -> `medium` if offered, else the next higher offered level, else the next lower one
 - Levels still loading -> stored effort, the backend drops unsupported params

<a id="interface-useReasoningLevels"></a>

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:32-34` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.
