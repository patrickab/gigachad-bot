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

## Imported by

- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](FactoryDocs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapDirectoryNode`](#interface-MapDirectoryNode) | interface | ×1 | ×2 | One directory of the map: its own parts, its subdirectories, and `tokens`, the sum of every part at or below it. | `src/frontend/features/factory/panel/mapAgentView.ts:12-17` |
| [`mapDirectoryTree`](#interface-mapDirectoryTree) | function | ×1 | ×1 | The parts as a tree of their directories, in the answer's order; the root's `tokens` is the sum of all parts. | `src/frontend/features/factory/panel/mapAgentView.ts:41-54` |
| [`readMapAgentView`](#interface-readMapAgentView) | function | ×1 | ×1 | What a launch of `role` loads of `repo`'s map; throws when the answer has a shape this frontend does not know. | `src/frontend/features/factory/panel/mapAgentView.ts:22-26` |

<a id="interface-MapDirectoryNode"></a>

**`MapDirectoryNode`** · `src/frontend/features/factory/panel/mapAgentView.ts:12-17` · interface · ×1 files · ×2 uses

```ts
export interface MapDirectoryNode
```

One directory of the map: its own parts, its subdirectories, and `tokens`, the sum of every part at or below it.

<a id="interface-mapDirectoryTree"></a>

**`mapDirectoryTree`** · `src/frontend/features/factory/panel/mapAgentView.ts:41-54` · function · ×1 files · ×1 uses

```ts
export function mapDirectoryTree(parts: readonly MapViewPart[]): MapDirectoryNode
```

The parts as a tree of their directories, in the answer's order; the root's `tokens` is the sum of all parts.

<a id="interface-readMapAgentView"></a>

**`readMapAgentView`** · `src/frontend/features/factory/panel/mapAgentView.ts:22-26` · function · ×1 files · ×1 uses

```ts
export async function readMapAgentView(repo: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` loads of `repo`'s map; throws when the answer has a shape this frontend does not know.
