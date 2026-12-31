# `src/frontend/features/pi/repo-map/RepoNodePage.tsx`

What the repo map tells of one file or directory, as one block of Markdown whose lines open the nodes they name.

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/components/content/MarkdownBlock.tsx`](../../../components/content/MarkdownBlock.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/features/pi/repo-map/nodePageMarkdown.ts`](nodePageMarkdown.ts.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](repoGraphs.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/repoMap.ts`](../../../lib/domain/repoMap.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../lib/repo-map/nodes.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](snapRepoMapView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateDot`](#interface-StateDot) | function | ×1 | ×1 | Only what needs attention is marked. | `src/frontend/features/pi/repo-map/RepoNodePage.tsx:19-22` |
| [`RepoNodePage`](#interface-RepoNodePage) | function | ×0 | ×0 | `onOpen` gets a node id: a file's path or a directory's with a trailing "/". | `src/frontend/features/pi/repo-map/RepoNodePage.tsx:40-66` |

<a id="interface-StateDot"></a>

**`StateDot`** · `src/frontend/features/pi/repo-map/RepoNodePage.tsx:19-22` · function · ×1 files · ×1 uses

```tsx
export function StateDot({ state }: { state: FileState })
```

Only what needs attention is marked.

<a id="interface-RepoNodePage"></a>

**`RepoNodePage`** · `src/frontend/features/pi/repo-map/RepoNodePage.tsx:40-66` · function · ×0 files · ×0 uses

```tsx
export function RepoNodePage({ repository, nodeId, isShown, onOpen, onOpenFile }: {
  repository: string
  nodeId: string
  isShown: boolean
  onOpen: OpenNode
  onOpenFile: (path: string) => void
})
```

`onOpen` gets a node id: a file's path or a directory's with a trailing "/".
