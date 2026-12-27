# `src/frontend/lib/client/api/factory.ts`

Backend calls to the agent factory: run any factory action, control task previews and read task diffs.

The agent factory runs coding agents in the background. Its actions go through one generic call; previews, diffs and image uploads have routes of their own in the backend.

Consumes:
- The factory core's action route, whose answers the schema leaves untyped
- Answer types named by the caller from `lib/factory-answers`

Provides:
- A refusal reaches the caller as an `ApiError` with the core's message, its code and its detail

Invariants:
- The calling Pi session (`origin`) is sent beside the parameters: the factory never reads it from them

Facts:
- The generic call's result type is the caller's claim and is not checked
- A refusal's detail can say `{force: true}`: the same removal would pass with force
- A preview is null when none was started or it was stopped

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../domain/factory.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](#interface-callFactory) | function | ×22 | ×36 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/client/api/factory.ts:20-30` |
| [`uploadFactoryImage`](#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:58-63` |
| [`getFactoryPreview`](#interface-getFactoryPreview) | function | ×1 | ×1 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:45-47` |
| [`getFactoryTaskDiff`](#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against its… | `src/frontend/lib/client/api/factory.ts:35-37` |
| [`postTaskQuestion`](#interface-postTaskQuestion) | function | ×1 | ×1 | A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. | `src/frontend/lib/client/api/factory.ts:40-42` |
| [`startFactoryPreview`](#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:49-51` |
| [`stopFactoryPreview`](#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:53-55` |

<a id="interface-callFactory"></a>

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:20-30` · function · ×22 files · ×36 uses

```ts
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T>
```

Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the
core's one-sentence message, its `code` (`invalid`, `not_found`, `busy`, `refused`, `failed`) and its `detail`
(`{force: true}` on a removal `force` would allow). `options.origin` names the calling Pi session, sent beside the
params: the factory reads it from the CLI's environment, never from params.

<a id="interface-uploadFactoryImage"></a>

**`uploadFactoryImage`** · `src/frontend/lib/client/api/factory.ts:58-63` · function · ×2 files · ×2 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

<a id="interface-getFactoryPreview"></a>

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

<a id="interface-getFactoryTaskDiff"></a>

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges>
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against its target branch or the commit it started on.

<a id="interface-postTaskQuestion"></a>

**`postTaskQuestion`** · `src/frontend/lib/client/api/factory.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function postTaskQuestion(id: string): Promise<ThreadSummary>
```

A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it.

<a id="interface-startFactoryPreview"></a>

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

<a id="interface-stopFactoryPreview"></a>

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```
