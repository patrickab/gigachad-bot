# `src/frontend/features/factory/ChangelogView.tsx`

?

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/LazyFactory.ts`](LazyFactory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChangelogView`](#interface-ChangelogView) | function | ×0 | ×0 | The changelog of the repository that `repo`, a directory in its checkout, belongs to; read when it opens. | `src/frontend/features/factory/ChangelogView.tsx:12-29` |

<a id="interface-ChangelogView"></a>

**`ChangelogView`** · `src/frontend/features/factory/ChangelogView.tsx:12-29` · function · ×0 files · ×0 uses

```tsx
export function ChangelogView({ repo }: { repo: string })
```

The changelog of the repository that `repo`, a directory in its checkout, belongs to; read when it opens.
