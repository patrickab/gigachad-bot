# `src/frontend/lib/domain/projects.ts`

?

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/files.ts`](files.ts.md)

## Imported by

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/lib/backend/api/documents.ts`](../backend/api/documents.ts.md)
- [`src/frontend/lib/backend/api/projects.ts`](../backend/api/projects.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../backend/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectDocument`](#interface-ProjectDocument) | interface | ×7 | ×31 |  | `src/frontend/lib/domain/projects.ts:3-10` |
| [`ProjectListItem`](#interface-ProjectListItem) | interface | ×7 | ×16 |  | `src/frontend/lib/domain/projects.ts:34-42` |
| [`ProjectData`](#interface-ProjectData) | interface | ×2 | ×11 |  | `src/frontend/lib/domain/projects.ts:21-26` |
| [`KanbanCard`](#interface-KanbanCard) | interface | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:14-19` |
| [`KanbanColumnId`](#interface-KanbanColumnId) | type | ×1 | ×11 |  | `src/frontend/lib/domain/projects.ts:12` |
| [`displayName`](#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:45-47` |

<a id="interface-ProjectDocument"></a>

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:3-10` · interface · ×7 files · ×31 uses

```ts
export interface ProjectDocument
```

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:34-42` · interface · ×7 files · ×16 uses

```ts
export interface ProjectListItem
```

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:21-26` · interface · ×2 files · ×11 uses

```ts
export interface ProjectData
```

<a id="interface-KanbanCard"></a>

**`KanbanCard`** · `src/frontend/lib/domain/projects.ts:14-19` · interface · ×1 files · ×4 uses

```ts
export interface KanbanCard
```

<a id="interface-KanbanColumnId"></a>

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:12` · type · ×1 files · ×11 uses

```ts
export type KanbanColumnId
```

<a id="interface-displayName"></a>

**`displayName`** · `src/frontend/lib/domain/projects.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function displayName(projects: ProjectListItem[], slug: string | null | undefined, path: string): string | undefined
```

The display name project `slug` gives its file `path`, undefined when it has none.
