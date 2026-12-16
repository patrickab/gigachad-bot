# `src/frontend/lib/backend/api/projects.ts`

Project, kanban card and project tab routes under /projects.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../domain/historyFile.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../domain/projects.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`addProjectCard`](#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:35-37` |
| [`createProject`](#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:19-21` |
| [`deleteProject`](#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:23-25` |
| [`deleteProjectCard`](#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:43-45` |
| [`listProjects`](#interface-listProjects) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:8-11` |
| [`loadProject`](#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:15-17` |
| [`moveProjectCard`](#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:39-41` |
| [`renameProject`](#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:31-33` |
| [`saveChat`](#interface-saveChat) | function | ×1 | ×2 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise. | `src/frontend/lib/backend/api/projects.ts:60-64` |
| [`setProjectArchived`](#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:27-29` |
| [`saveProjectTab`](#interface-saveProjectTab) | function | ×0 | ×0 |  | `src/frontend/lib/backend/api/projects.ts:54-57` |

<a id="interface-addProjectCard"></a>

**`addProjectCard`** · `src/frontend/lib/backend/api/projects.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

<a id="interface-createProject"></a>

**`createProject`** · `src/frontend/lib/backend/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

<a id="interface-deleteProject"></a>

**`deleteProject`** · `src/frontend/lib/backend/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

<a id="interface-deleteProjectCard"></a>

**`deleteProjectCard`** · `src/frontend/lib/backend/api/projects.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

<a id="interface-listProjects"></a>

**`listProjects`** · `src/frontend/lib/backend/api/projects.ts:8-11` · function · ×1 files · ×1 uses

```ts
export async function listProjects(signal?: AbortSignal): Promise<ProjectListItem[]>
```

<a id="interface-loadProject"></a>

**`loadProject`** · `src/frontend/lib/backend/api/projects.ts:15-17` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

<a id="interface-moveProjectCard"></a>

**`moveProjectCard`** · `src/frontend/lib/backend/api/projects.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

<a id="interface-renameProject"></a>

**`renameProject`** · `src/frontend/lib/backend/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

<a id="interface-saveChat"></a>

**`saveChat`** · `src/frontend/lib/backend/api/projects.ts:60-64` · function · ×1 files · ×2 uses

```ts
export async function saveChat(historyFile: string, projectSlug: string | null, messages: Message[], opts: { chatId: string; title: string; usage?: Usage }): Promise<void>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.

<a id="interface-setProjectArchived"></a>

**`setProjectArchived`** · `src/frontend/lib/backend/api/projects.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

<a id="interface-saveProjectTab"></a>

**`saveProjectTab`** · `src/frontend/lib/backend/api/projects.ts:54-57` · function · ×0 files · ×0 uses

```ts
export async function saveProjectTab(name: string, filename: string, messages: Message[], opts: SaveProjectTabOptions = {}): Promise<{ status: string }>
```
