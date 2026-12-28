# `src/frontend/hooks/useLatestRequest.ts`

React hook that lets only the newest of several overlapping requests deliver its answer

Provides:
- The answer of a request overtaken by a later run or a cancel is dropped
- Each run resolves to whether its result was applied

Facts:
- Without a failure handler the run rejects even when the failed request was already overtaken
- Overtaken requests are ignored, not aborted
- Unmounting does not cancel by itself

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../features/conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/latex/useSynctex.ts`](../features/latex/useSynctex.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](../features/latex/useTexProject.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLatestRequest`](#interface-useLatestRequest) | function | ×3 | ×5 | `run` hands a request's answer or failure to its callbacks unless a later `run` or `cancel` overtook it. | `src/frontend/hooks/useLatestRequest.ts:11-32` |

<a id="interface-useLatestRequest"></a>

**`useLatestRequest`** · `src/frontend/hooks/useLatestRequest.ts:11-32` · function · ×3 files · ×5 uses

```ts
export function useLatestRequest()
```

`run` hands a request's answer or failure to its callbacks unless a later `run` or `cancel` overtook it.

`run` resolves whether `onResult` ran. Without `onFailure` it rejects with the request's failure, overtaken or not.
