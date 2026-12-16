# `src/frontend/hooks/useFrameAttachment.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](../features/learn/LearnProvider.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFrameAttachment`](#interface-useFrameAttachment) | function | ×1 | ×1 | Which tab a shared frame (learn) is laid over: the tab the tab picker previews while it shows one, else the frontmost. | `src/frontend/hooks/useFrameAttachment.ts:11-19` |

<a id="interface-useFrameAttachment"></a>

**`useFrameAttachment`** · `src/frontend/hooks/useFrameAttachment.ts:11-19` · function · ×1 files · ×1 uses

```ts
export function useFrameAttachment<A extends { peek?: boolean }>()
```

Which tab a shared frame (learn) is laid over: the tab the tab picker previews while it shows one, else the frontmost.

- `attach(next)` registers a tab's slot as frontmost or, with `peek`, previewed, and returns the detach
- A preview of a tab without a frame leaves the frame with the frontmost tab
