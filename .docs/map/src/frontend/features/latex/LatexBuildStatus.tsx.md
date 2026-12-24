# `src/frontend/features/latex/LatexBuildStatus.tsx`

Top bar indicator of the LaTeX build: building, built or failed, with the TeX errors and log tail on click.

Consumes:
- The build state of the shared LaTeX build hook: running flag, last result, request failure

Provides:
- Tells a missing LaTeX installation apart from a failed build
- Names an error's file only when it is not the shown file, relative to the project folder

Invariants:
- A request failure takes precedence over the last build result, both in the text and in the details

Facts:
- Only a problem state is clickable; before the first build nothing renders

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../hooks/useLatexBuild.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexBuildStatus`](#interface-LatexBuildStatus) | function | ×1 | ×1 | Build status in the top bar: a dot and a few words. A failure opens the parsed TeX errors and the log tail. | `src/frontend/features/latex/LatexBuildStatus.tsx:31-64` |

<a id="interface-LatexBuildStatus"></a>

**`LatexBuildStatus`** · `src/frontend/features/latex/LatexBuildStatus.tsx:31-64` · function · ×1 files · ×1 uses

```tsx
export function LatexBuildStatus({ build, path, folder }: { build: LatexBuildState; path: string; folder: string })
```

Build status in the top bar: a dot and a few words. A failure opens the parsed TeX errors and the log tail.

- An error in another file than the shown `path` names its file, relative to the project `folder`
