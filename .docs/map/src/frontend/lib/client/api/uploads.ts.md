# `src/frontend/lib/client/api/uploads.ts`

Chat upload routes under /files.

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../generated/openapi.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`uploadFile`](#interface-uploadFile) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/uploads.ts:33-38` |
| [`deleteAttachment`](#interface-deleteAttachment) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/uploads.ts:51-55` |
| [`parseFiles`](#interface-parseFiles) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/uploads.ts:45-49` |

<a id="interface-uploadFile"></a>

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:33-38` · function · ×3 files · ×4 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

<a id="interface-deleteAttachment"></a>

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:51-55` · function · ×1 files · ×1 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

<a id="interface-parseFiles"></a>

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:45-49` · function · ×1 files · ×1 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```
