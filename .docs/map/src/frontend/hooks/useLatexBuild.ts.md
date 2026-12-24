# `src/frontend/hooks/useLatexBuild.ts`

React hook that builds a LaTeX project's PDF on demand and whenever a file in its folder changes

The desktop LaTeX workbench and the phone's document view both show a PDF that keeps up with its sources, whoever edits them. This hook asks the backend to build, queues follow-up builds and holds the outcome.

Consumes:
- The backend's LaTeX build request, whose answer names a PDF path, and which answers 503 when latexmk is not installed
- Change reports for the files in the project folder, except those the backend's watch skips, such as LaTeX build output

Provides:
- The latest good PDF's URL, which survives later failed builds
- A trigger that resolves once a build started after the call has finished

Invariants:
- Builds of one root never overlap; triggers during a build collapse into one follow-up
- Switching to another root starts clean and drops answers of the old root's build

Facts:
- A build with LaTeX errors is a result, while a request that failed is a separate failure
- Every build with new content has a new PDF path, so a reader's bytes never change under it
- Without a root file nothing builds and nothing is watched

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useFollowFiles.ts`](useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../lib/domain/latex.ts.md)
- [`src/frontend/lib/latexBuildQueue.ts`](../lib/latexBuildQueue.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../features/latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLatexBuild`](#interface-useLatexBuild) | function | ×2 | ×2 | Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes. | `src/frontend/hooks/useLatexBuild.ts:47-74` |
| [`LatexBuildState`](#interface-LatexBuildState) | interface | ×1 | ×2 |  | `src/frontend/hooks/useLatexBuild.ts:20-27` |
| [`LatexFailure`](#interface-LatexFailure) | interface | ×0 | ×0 | Why no build could run at all: `notInstalled` when the backend has no `latexmk`. | `src/frontend/hooks/useLatexBuild.ts:15-18` |

<a id="interface-useLatexBuild"></a>

**`useLatexBuild`** · `src/frontend/hooks/useLatexBuild.ts:47-74` · function · ×2 files · ×2 uses

```ts
export function useLatexBuild(root: string | null, { folder }: { folder: string }): LatexBuildState & { trigger: () => Promise<void> }
```

Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes.

- `trigger()` resolves when a build started after the call has finished, builds never overlap and extra triggers collapse into one follow-up
- Without a `root` nothing builds and nothing is followed
- A failed build keeps the last good PDF, an error reply is a result with `ok: false`, a failed request a `failure`
- Another `root` starts clean: the old PDF is gone and an answer of an old build is dropped
- A change of any file in the `folder` (an open buffer, a `.bib`, an image, an edit of the agent, a shell or another device) triggers a build, build output does not

<a id="interface-LatexBuildState"></a>

**`LatexBuildState`** · `src/frontend/hooks/useLatexBuild.ts:20-27` · interface · ×1 files · ×2 uses

```ts
export interface LatexBuildState
```

<a id="interface-LatexFailure"></a>

**`LatexFailure`** · `src/frontend/hooks/useLatexBuild.ts:15-18` · interface · ×0 files · ×0 uses

```ts
export interface LatexFailure
```

Why no build could run at all: `notInstalled` when the backend has no `latexmk`.
