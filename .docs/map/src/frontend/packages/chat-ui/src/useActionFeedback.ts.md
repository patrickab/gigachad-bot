# `src/frontend/packages/chat-ui/src/useActionFeedback.ts`

Lets a button show for a moment whether its last action, such as a copy, succeeded or failed.

Provides:
- Running an async action and reporting `succeeded` for 1.5 s or `failed` for 4 s, then `idle`
- The copy button's icon for each outcome

Facts:
- The icon says nothing to a screen reader: render an alert beside the button

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/VisualActions.tsx`](../../../components/content/VisualActions.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../../../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](../../../features/store/StoreDetail.tsx.md)
- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useActionFeedback`](#interface-useActionFeedback) | function | ×7 | ×7 | Runs an action and reports its outcome for a moment once it has settled; a rejection counts as failed. | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:15-28` |
| [`COPY_ICONS`](#interface-COPY_ICONS) | constant | ×5 | ×5 |  | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:12` |
| [`ActionOutcome`](#interface-ActionOutcome) | type | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:8` |

<a id="interface-useActionFeedback"></a>

**`useActionFeedback`** · `src/frontend/packages/chat-ui/src/useActionFeedback.ts:15-28` · function · ×7 files · ×7 uses

```ts
export function useActionFeedback(): { outcome: ActionOutcome; run: (action: () => Promise<void>) => void }
```

Runs an action and reports its outcome for a moment once it has settled; a rejection counts as failed.

<a id="interface-COPY_ICONS"></a>

**`COPY_ICONS`** · `src/frontend/packages/chat-ui/src/useActionFeedback.ts:12` · constant · ×5 files · ×5 uses

```ts
export const COPY_ICONS
```

<a id="interface-ActionOutcome"></a>

**`ActionOutcome`** · `src/frontend/packages/chat-ui/src/useActionFeedback.ts:8` · type · ×0 files · ×0 uses

```ts
export type ActionOutcome
```
