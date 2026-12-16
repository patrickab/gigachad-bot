# `src/frontend/lib/backend/api/uploads.ts`

Chat upload routes under /files.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`uploadFile`](#interface-uploadFile) | function | ×3 | ×4 |  | `src/frontend/lib/backend/api/uploads.ts:12-15` |
| [`deleteAttachment`](#interface-deleteAttachment) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:27-29` |
| [`parseFiles`](#interface-parseFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:22-25` |

<a id="interface-uploadFile"></a>

**`uploadFile`** · `src/frontend/lib/backend/api/uploads.ts:12-15` · function · ×3 files · ×4 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

<a id="interface-deleteAttachment"></a>

**`deleteAttachment`** · `src/frontend/lib/backend/api/uploads.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

<a id="interface-parseFiles"></a>

**`parseFiles`** · `src/frontend/lib/backend/api/uploads.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```
