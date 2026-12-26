# `src/frontend/features/factory/panel/FactoryDocs.tsx`

The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../../../components/ui/TreeGuides.tsx.md)
- [`src/frontend/features/factory/panel/mapAgentView.ts`](mapAgentView.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryDocs`](#interface-FactoryDocs) | function | ×1 | ×1 | The Docs tab of `repo`: its map as an agent of the chosen role loads it, or the map's explorer. | `src/frontend/features/factory/panel/FactoryDocs.tsx:154-185` |

<a id="interface-FactoryDocs"></a>

**`FactoryDocs`** · `src/frontend/features/factory/panel/FactoryDocs.tsx:154-185` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo }: { repo: string })
```

The Docs tab of `repo`: its map as an agent of the chosen role loads it, or the map's explorer.
