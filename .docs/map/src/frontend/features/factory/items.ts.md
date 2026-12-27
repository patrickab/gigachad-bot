# `src/frontend/features/factory/items.ts`

Defines how a workspace tab names a factory board or one of its tasks, and reads that name back

Provides:
- The path format of factory tabs: the repository path for a board, `<taskId>@<repo path>` for a task

Invariants:
- Repository paths must be absolute: the leading slash is what keeps a path containing `@` from reading as a task
- Task ids must not contain `@` or `/`

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/deepLink.ts`](../../app/_components/deepLink.ts.md)
- [`src/frontend/app/_components/useTabRecording.ts`](../../app/_components/useTabRecording.ts.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseFactoryPath`](#interface-parseFactoryPath) | function | ×4 | ×4 | Repo path and task a factory item's path names. | `src/frontend/features/factory/items.ts:12-15` |
| [`factoryItem`](#interface-factoryItem) | function | ×3 | ×4 | Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given. | `src/frontend/features/factory/items.ts:7-9` |

<a id="interface-parseFactoryPath"></a>

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×4 files · ×4 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

Repo path and task a factory item's path names.

<a id="interface-factoryItem"></a>

**`factoryItem`** · `src/frontend/features/factory/items.ts:7-9` · function · ×3 files · ×4 uses

```ts
export function factoryItem(repo: string, taskId?: string): WorkspaceItem
```

Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given.
