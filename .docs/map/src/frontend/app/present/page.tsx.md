# `src/frontend/app/present/page.tsx`

The presentation window page (`/present?pdf=…&role=…&channel=…`) the LaTeX workbench's Present button opens.

## Directory

- [`src/frontend/app/present/`](../present.md)

## Imports

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/presentParams.ts`](../../features/latex/present/presentParams.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 | A presentation window the LaTeX workbench's Present button opens:… | `src/frontend/app/present/page.tsx:23-36` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/present/page.tsx:23-36` · function · ×0 files · ×0 uses

```tsx
export default function PresentPage()
```

A presentation window the LaTeX workbench's Present button opens: `/present?pdf=<url>&role=audience|presenter&channel=<id>`.
