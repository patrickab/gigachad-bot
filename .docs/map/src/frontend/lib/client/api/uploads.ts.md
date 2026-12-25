# `src/frontend/lib/client/api/uploads.ts`

Uploads, parses and deletes chat attachments, and keeps recent media in memory to avoid downloading it again.

Consumes:
- Backend routes under `/api/files`

Provides:
- An uploaded file as a chat attachment
- A local source for an image, video or PDF this page uploaded, by attachment URL

Invariants:
- A file's `blob:` URL is not revoked while the file is still kept for its attachment

State:
- The last 20 uploaded media files by attachment URL, and one `blob:` URL per file, in module memory

Facts:
- Uploads have a deadline that grows with file size, so one the backend does not answer fails instead of hanging
- After the oldest of more than 20 files is dropped its `blob:` URL is revoked and a chat upload loads from the backend; a video pasted to Pi has no source then, its attachment URL is no backend address

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mediaSource`](#interface-mediaSource) | function | ×4 | ×7 | The source to show an attachment from: the uploaded file while this page has it, else `url`. | `src/frontend/lib/client/api/uploads.ts:60-63` |
| [`uploadFile`](#interface-uploadFile) | function | ×4 | ×5 |  | `src/frontend/lib/client/api/uploads.ts:81-88` |
| [`parseFiles`](#interface-parseFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/uploads.ts:96-100` |
| [`deleteAttachment`](#interface-deleteAttachment) | function | ×1 | ×3 |  | `src/frontend/lib/client/api/uploads.ts:102-106` |
| [`keepLocalFile`](#interface-keepLocalFile) | function | ×1 | ×1 | Show and read the attachment at `url` from `file` from now on. | `src/frontend/lib/client/api/uploads.ts:43-52` |
| [`localFile`](#interface-localFile) | function | ×1 | ×1 | The file this page uploaded as the attachment at `url`, none when it is not kept. | `src/frontend/lib/client/api/uploads.ts:55-57` |
| [`objectUrlOf`](#interface-objectUrlOf) | function | ×1 | ×1 | The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`. | `src/frontend/lib/client/api/uploads.ts:26-32` |
| [`releaseObjectUrl`](#interface-releaseObjectUrl) | function | ×1 | ×1 | Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). | `src/frontend/lib/client/api/uploads.ts:35-40` |

<a id="interface-mediaSource"></a>

**`mediaSource`** · `src/frontend/lib/client/api/uploads.ts:60-63` · function · ×4 files · ×7 uses

```ts
export function mediaSource(url: string): string
```

The source to show an attachment from: the uploaded file while this page has it, else `url`.

<a id="interface-uploadFile"></a>

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:81-88` · function · ×4 files · ×5 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

<a id="interface-parseFiles"></a>

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:96-100` · function · ×2 files · ×2 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

<a id="interface-deleteAttachment"></a>

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:102-106` · function · ×1 files · ×3 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

<a id="interface-keepLocalFile"></a>

**`keepLocalFile`** · `src/frontend/lib/client/api/uploads.ts:43-52` · function · ×1 files · ×1 uses

```ts
export function keepLocalFile(url: string, file: File): void
```

Show and read the attachment at `url` from `file` from now on.

<a id="interface-localFile"></a>

**`localFile`** · `src/frontend/lib/client/api/uploads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function localFile(url: string): File | undefined
```

The file this page uploaded as the attachment at `url`, none when it is not kept.

<a id="interface-objectUrlOf"></a>

**`objectUrlOf`** · `src/frontend/lib/client/api/uploads.ts:26-32` · function · ×1 files · ×1 uses

```ts
export function objectUrlOf(file: File): string
```

The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`.

<a id="interface-releaseObjectUrl"></a>

**`releaseObjectUrl`** · `src/frontend/lib/client/api/uploads.ts:35-40` · function · ×1 files · ×1 uses

```ts
export function releaseObjectUrl(file: File): void
```

Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`).
