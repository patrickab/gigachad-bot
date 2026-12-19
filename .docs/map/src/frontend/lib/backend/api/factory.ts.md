# `src/frontend/lib/backend/api/factory.ts`

Factory routes: every factory action through the core (`POST /api/factory/call`), and the task previews and task diffs…

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../domain/factory.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](#interface-callFactory) | function | ×19 | ×36 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/backend/api/factory.ts:12-19` |
| [`getFactoryActions`](#interface-getFactoryActions) | function | ×1 | ×1 | The core's actions with their parameter schemas. | `src/frontend/lib/backend/api/factory.ts:22-24` |
| [`getFactoryPreview`](#interface-getFactoryPreview) | function | ×1 | ×2 | The task's preview, null when none was started. | `src/frontend/lib/backend/api/factory.ts:36-38` |
| [`getFactoryTaskDiff`](#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code against where it branched off its target. | `src/frontend/lib/backend/api/factory.ts:27-29` |
| [`startFactoryPreview`](#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:40-42` |
| [`stopFactoryPreview`](#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:44-46` |
| [`uploadFactoryImage`](#interface-uploadFactoryImage) | function | ×1 | ×1 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/backend/api/factory.ts:49-52` |

<a id="interface-callFactory"></a>

**`callFactory`** · `src/frontend/lib/backend/api/factory.ts:12-19` · function · ×19 files · ×36 uses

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

<a id="interface-getFactoryActions"></a>

**`getFactoryActions`** · `src/frontend/lib/backend/api/factory.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function getFactoryActions(): Promise<FactoryActions>
```

The core's actions with their parameter schemas.

<a id="interface-getFactoryPreview"></a>

**`getFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:36-38` · function · ×1 files · ×2 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

<a id="interface-getFactoryTaskDiff"></a>

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/factory.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff>
```

The backend's diff of the task's code against where it branched off its target.

<a id="interface-startFactoryPreview"></a>

**`startFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

<a id="interface-stopFactoryPreview"></a>

**`stopFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

<a id="interface-uploadFactoryImage"></a>

**`uploadFactoryImage`** · `src/frontend/lib/backend/api/factory.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.
