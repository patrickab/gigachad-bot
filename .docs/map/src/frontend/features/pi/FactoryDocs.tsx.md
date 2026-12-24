# `src/frontend/features/pi/FactoryDocs.tsx`

Docs tab of the factory panel: which parts of the repository map an agent role loads, or the map's own explorer page.

Factory agents start with parts of the repository's map in their context. This tab shows the owner what an orchestrator or a coder gets, as a directory tree with each part's size, whether it is always loaded or on demand, and its text. A third view embeds the repository map's explorer, the web page for browsing the whole map.

Consumes:
- The factory's answer for one role's view of the map, read per repository
- The page of the host's separate repo map explorer service, passed on by the backend and addressed by the last segment of the repository's path

Provides:
- The tab's content for one repository, with a link that opens the explorer in a new browser tab

Invariants:
- Only the repository's root row starts open
- A directory's token number is the subtotal of everything below it

State:
- The chosen view, the role last chosen and the open rows, in component state

Facts:
- Mounting starts the read of the orchestrator's view; switching to the other role reads that role's view
- The explorer frame is mounted only while its view is chosen; going there keeps the role but drops the tree's open rows
- A directory with one part and no subdirectory is drawn as a single row that opens straight to its text
- Texts are shown inline as Markdown because the parts are no files on disk that an editor could open

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../../components/ui/TreeGuides.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/mapAgentView.ts`](mapAgentView.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryDocs`](#interface-FactoryDocs) | function | ×1 | ×1 | The Docs tab of `repo`: its map as an agent of the chosen role loads it, or the map's explorer. | `src/frontend/features/pi/FactoryDocs.tsx:155-186` |

<a id="interface-FactoryDocs"></a>

**`FactoryDocs`** · `src/frontend/features/pi/FactoryDocs.tsx:155-186` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo }: { repo: string })
```

The Docs tab of `repo`: its map as an agent of the chosen role loads it, or the map's explorer.
