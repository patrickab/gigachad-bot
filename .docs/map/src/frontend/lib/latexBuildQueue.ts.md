# `src/frontend/lib/latexBuildQueue.ts`

Queue that runs LaTeX builds one at a time and merges requests made meanwhile into one more build

Consumes:
- A build function that never throws

Provides:
- A trigger that resolves once a build started after the call has finished

Invariants:
- However many triggers arrive during a build, exactly one build follows it

Facts:
- A build that throws drops the requested follow-up and rejects for everyone waiting
- Triggers that keep arriving during each build extend the wait of all earlier callers

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../hooks/useLatexBuild.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createBuildQueue`](#interface-createBuildQueue) | function | ×2 | ×2 | Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished. | `src/frontend/lib/latexBuildQueue.ts:9-30` |

<a id="interface-createBuildQueue"></a>

**`createBuildQueue`** · `src/frontend/lib/latexBuildQueue.ts:9-30` · function · ×2 files · ×2 uses

```ts
export function createBuildQueue(build: () => Promise<void>): () => Promise<void>
```

Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished.

- A trigger during a build asks for exactly one more build after it, however many arrive
- `build` must not throw
