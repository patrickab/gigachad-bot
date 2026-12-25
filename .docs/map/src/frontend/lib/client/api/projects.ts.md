# `src/frontend/lib/client/api/projects.ts`

Backend calls for projects, their kanban cards and the chats saved inside them.

Consumes:
- Backend routes under `/api/projects`, and the plain chat-history save

Provides:
- Creating, renaming, archiving and deleting projects, and editing their cards
- One save for any chat, choosing between its project and the plain histories, that answers the new revision and, given an expected one, rejects with status 412 when the stored chat has another

Invariants:
- A chat goes through its project's route only when its file lies in the project the caller names; any other chat is saved as a plain history

Facts:
- A card's state is a plain string on the wire and is only cast to the UI's states
- Renaming answers a slug, and callers must take the project's slug from it

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/api/chat.ts`](chat.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../domain/historyFile.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../domain/projects.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveChat`](#interface-saveChat) | function | ×3 | ×3 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.… | `src/frontend/lib/client/api/projects.ts:82-90` |
| [`addProjectCard`](#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:42-45` |
| [`createProject`](#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:25-27` |
| [`deleteProject`](#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:29-32` |
| [`deleteProjectCard`](#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:52-55` |
| [`listProjects`](#interface-listProjects) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:13-16` |
| [`loadProject`](#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:21-23` |
| [`moveProjectCard`](#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:47-50` |
| [`renameProject`](#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:38-40` |
| [`setProjectArchived`](#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:34-36` |
| [`saveProjectTab`](#interface-saveProjectTab) | function | ×0 | ×0 |  | `src/frontend/lib/client/api/projects.ts:66-76` |

<a id="interface-saveChat"></a>

**`saveChat`** · `src/frontend/lib/client/api/projects.ts:82-90` · function · ×3 files · ×3 uses

```ts
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  opts: { chatId: string; title: string; usage?: Usage; expectedRevision?: string },
): Promise<string>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.
Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.

<a id="interface-addProjectCard"></a>

**`addProjectCard`** · `src/frontend/lib/client/api/projects.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

<a id="interface-createProject"></a>

**`createProject`** · `src/frontend/lib/client/api/projects.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

<a id="interface-deleteProject"></a>

**`deleteProject`** · `src/frontend/lib/client/api/projects.ts:29-32` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

<a id="interface-deleteProjectCard"></a>

**`deleteProjectCard`** · `src/frontend/lib/client/api/projects.ts:52-55` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

<a id="interface-listProjects"></a>

**`listProjects`** · `src/frontend/lib/client/api/projects.ts:13-16` · function · ×1 files · ×1 uses

```ts
export async function listProjects(signal?: AbortSignal): Promise<ProjectListItem[]>
```

<a id="interface-loadProject"></a>

**`loadProject`** · `src/frontend/lib/client/api/projects.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

<a id="interface-moveProjectCard"></a>

**`moveProjectCard`** · `src/frontend/lib/client/api/projects.ts:47-50` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

<a id="interface-renameProject"></a>

**`renameProject`** · `src/frontend/lib/client/api/projects.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

<a id="interface-setProjectArchived"></a>

**`setProjectArchived`** · `src/frontend/lib/client/api/projects.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

<a id="interface-saveProjectTab"></a>

**`saveProjectTab`** · `src/frontend/lib/client/api/projects.ts:66-76` · function · ×0 files · ×0 uses

```ts
export async function saveProjectTab(name: string, filename: string, messages: Message[], opts: SaveProjectTabOptions = {}): Promise<SavedTab>
```
