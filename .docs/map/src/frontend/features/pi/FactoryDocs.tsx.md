# `src/frontend/features/pi/FactoryDocs.tsx`

The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/mapAgentView.ts`](mapAgentView.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryDocs`](#interface-FactoryDocs) | function | ×1 | ×1 | What an agent of the chosen role loads of `repo`'s map, read on mount and on each role switch. | `src/frontend/features/pi/FactoryDocs.tsx:74-92` |

<a id="interface-FactoryDocs"></a>

**`FactoryDocs`** · `src/frontend/features/pi/FactoryDocs.tsx:74-92` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo }: { repo: string })
```

What an agent of the chosen role loads of `repo`'s map, read on mount and on each role switch.
