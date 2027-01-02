# `src/frontend/lib/domain/readOneAtATime.ts`

Runs a read, build or other repeatable job one at a time: calls during a run share the one run that follows it.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../../features/editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../hooks/useLatexBuild.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../client/state/factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readOneAtATime`](#interface-readOneAtATime) | function | ×4 | ×4 | `read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it. | `src/frontend/lib/domain/readOneAtATime.ts:4-19` |

<a id="interface-readOneAtATime"></a>

**`readOneAtATime`** · `src/frontend/lib/domain/readOneAtATime.ts:4-19` · function · ×4 files · ×4 uses

```ts
export function readOneAtATime<T>(read: () => Promise<T>): () => Promise<T>
```

`read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it.
