# `src/frontend/lib/client/api/factory.ts`

Backend calls to the agent factory: run any factory action, control task previews and read task diffs.

The agent factory runs coding agents in the background. Its actions go through one generic call; previews, diffs, image uploads and the list of actions have routes of their own in the backend.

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

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](#interface-callFactory) | function | ×21 | ×34 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/client/api/factory.ts:15-22` |
| [`uploadFactoryImage`](#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:50-55` |
| [`getFactoryActions`](#interface-getFactoryActions) | function | ×1 | ×1 | The core's actions with their parameter schemas, read as the domain's typed catalogue (the schema leaves them open). | `src/frontend/lib/client/api/factory.ts:25-27` |
| [`getFactoryPreview`](#interface-getFactoryPreview) | function | ×1 | ×2 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:37-39` |
| [`getFactoryTaskDiff`](#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code against where it branched off its target. | `src/frontend/lib/client/api/factory.ts:32-34` |
| [`startFactoryPreview`](#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:41-43` |
| [`stopFactoryPreview`](#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:45-47` |

<a id="interface-callFactory"></a>

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:15-22` · function · ×21 files · ×34 uses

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

**`uploadFactoryImage`** · `src/frontend/lib/client/api/factory.ts:50-55` · function · ×2 files · ×2 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

<a id="interface-getFactoryActions"></a>

**`getFactoryActions`** · `src/frontend/lib/client/api/factory.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function getFactoryActions(): Promise<FactoryActions>
```

The core's actions with their parameter schemas, read as the domain's typed catalogue (the schema leaves them open).

<a id="interface-getFactoryPreview"></a>

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:37-39` · function · ×1 files · ×2 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

<a id="interface-getFactoryTaskDiff"></a>

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff>
```

The backend's diff of the task's code against where it branched off its target.

<a id="interface-startFactoryPreview"></a>

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

<a id="interface-stopFactoryPreview"></a>

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```
