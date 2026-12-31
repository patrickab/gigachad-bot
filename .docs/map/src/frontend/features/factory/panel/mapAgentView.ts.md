# `src/frontend/features/factory/panel/mapAgentView.ts`

Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts

The repository map is a set of notes per directory and file, parts of which are loaded into an agent when it starts. The Factory sidebar's Docs tab uses this to show what a role would load and what it costs in tokens.

Consumes:
- The factory's `map.agentView` answer for a repository and a role, checked by the shared answer parser

Provides:
- The checked answer; an unknown shape throws
- A directory tree whose token counts include everything below, the root holding the total

Invariants:
- No part is dropped: a directory named only by a deeper part still gets a node

Facts:
- A part's path is its directory, with the empty string for the root, where the always-loaded parts sit

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](FactoryDocs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapDirectoryNode`](#interface-MapDirectoryNode) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/mapAgentView.ts:8-15` |
| [`mapAgentViewResource`](#interface-mapAgentViewResource) | constant | ×1 | ×2 | What a launch of `role` loads of `repo`'s map, shared by the list and the parts: the answer holds the text of every… | `src/frontend/features/factory/panel/mapAgentView.ts:32` |
| [`mapDirectoryTree`](#interface-mapDirectoryTree) | function | ×1 | ×1 | The parts as a tree of their directories; a directory only a deeper part names gets its node too. | `src/frontend/features/factory/panel/mapAgentView.ts:42-55` |

<a id="interface-MapDirectoryNode"></a>

**`MapDirectoryNode`** · `src/frontend/features/factory/panel/mapAgentView.ts:8-15` · interface · ×1 files · ×2 uses

```ts
export interface MapDirectoryNode
```

<a id="interface-mapAgentViewResource"></a>

**`mapAgentViewResource`** · `src/frontend/features/factory/panel/mapAgentView.ts:32` · constant · ×1 files · ×2 uses

```ts
export const mapAgentViewResource
```

What a launch of `role` loads of `repo`'s map, shared by the list and the parts: the answer holds the text of every part.

<a id="interface-mapDirectoryTree"></a>

**`mapDirectoryTree`** · `src/frontend/features/factory/panel/mapAgentView.ts:42-55` · function · ×1 files · ×1 uses

```ts
export function mapDirectoryTree(parts: readonly MapViewPart[]): MapDirectoryNode
```

The parts as a tree of their directories; a directory only a deeper part names gets its node too.
