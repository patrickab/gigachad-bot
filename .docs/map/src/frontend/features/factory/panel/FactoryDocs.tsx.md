# `src/frontend/features/factory/panel/FactoryDocs.tsx`

Page showing how much of the repository's map an orchestrator or coder agent loads, with token counts and texts

The map is the repository's per-file and per-directory description that agents read. A third view embeds the map explorer's own web page in a frame.

Consumes:
- The map as an agent of a role sees it, read as parts with token counts, each always loaded or on demand
- The URL of the repo map explorer for the repository

Provides:
- A directory tree of the map's parts with tokens summed per folder, and each part's text on expanding
- A link that opens the explorer in a new tab

State:
- Chosen view, chosen role and the open tree rows, in component state

Facts:
- The explorer view keeps the last chosen role, and the role's map is read also while the explorer shows
- The explorer is addressed by the repository folder's base name, not its path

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
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../pi/factory/snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryDocs`](#interface-FactoryDocs) | function | ×0 | ×0 |  | `src/frontend/features/factory/panel/FactoryDocs.tsx:135-166` |

<a id="interface-FactoryDocs"></a>

**`FactoryDocs`** · `src/frontend/features/factory/panel/FactoryDocs.tsx:135-166` · function · ×0 files · ×0 uses

```tsx
export function FactoryDocs({ repo }: { repo: string })
```
