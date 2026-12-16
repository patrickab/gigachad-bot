# `src/frontend/features/latex/LatexBuildStatus.tsx`

?

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/latex/useLatexBuild.ts`](useLatexBuild.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexBuildStatus`](#interface-LatexBuildStatus) | function | ×1 | ×1 | Build status in the top bar: a dot and a few words. A failure opens the parsed TeX errors and the log tail. | `src/frontend/features/latex/LatexBuildStatus.tsx:29-62` |

<a id="interface-LatexBuildStatus"></a>

**`LatexBuildStatus`** · `src/frontend/features/latex/LatexBuildStatus.tsx:29-62` · function · ×1 files · ×1 uses

```tsx
export function LatexBuildStatus({ build, path, folder }: { build: LatexBuildState; path: string; folder: string })
```

Build status in the top bar: a dot and a few words. A failure opens the parsed TeX errors and the log tail.

- An error in another file than the shown `path` names its file, relative to the project `folder`
