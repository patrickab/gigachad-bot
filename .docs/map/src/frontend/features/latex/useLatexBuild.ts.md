# `src/frontend/features/latex/useLatexBuild.ts`

Builds a LaTeX project's root on demand and whenever a file in its folder changes; builds never overlap.

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/features/latex/latexBuild.ts`](latexBuild.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexBuildStatus.tsx`](LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexBuildState`](#interface-LatexBuildState) | interface | ×1 | ×2 |  | `src/frontend/features/latex/useLatexBuild.ts:19-26` |
| [`useLatexBuild`](#interface-useLatexBuild) | function | ×1 | ×1 | Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes. | `src/frontend/features/latex/useLatexBuild.ts:46-73` |
| [`LatexFailure`](#interface-LatexFailure) | interface | ×0 | ×0 | Why no build could run at all: `notInstalled` when the backend has no `latexmk`. | `src/frontend/features/latex/useLatexBuild.ts:14-17` |

<a id="interface-LatexBuildState"></a>

**`LatexBuildState`** · `src/frontend/features/latex/useLatexBuild.ts:19-26` · interface · ×1 files · ×2 uses

```ts
export interface LatexBuildState
```

<a id="interface-useLatexBuild"></a>

**`useLatexBuild`** · `src/frontend/features/latex/useLatexBuild.ts:46-73` · function · ×1 files · ×1 uses

```ts
export function useLatexBuild(root: string | null, { folder }: { folder: string }): LatexBuildState & { trigger: () => Promise<void> }
```

Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes.

- `trigger()` resolves when a build started after the call has finished, builds never overlap and extra triggers collapse into one follow-up
- Without a `root` nothing builds and nothing is followed
- A failed build keeps the last good PDF, an error reply is a result with `ok: false`, a failed request a `failure`
- Another `root` starts clean: the old PDF is gone and an answer of an old build is dropped
- A change of any file in the `folder` (an open buffer, a `.bib`, an image, an edit of the agent, a shell or another device) triggers a build, build output does not

<a id="interface-LatexFailure"></a>

**`LatexFailure`** · `src/frontend/features/latex/useLatexBuild.ts:14-17` · interface · ×0 files · ×0 uses

```ts
export interface LatexFailure
```

Why no build could run at all: `notInstalled` when the backend has no `latexmk`.
