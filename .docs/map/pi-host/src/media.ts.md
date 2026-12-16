# `pi-host/src/media.ts`

Content-addressed store for tool-result images, so frames and history carry a hash instead of inline base64.

## Directory

- [`pi-host/src/`](../src.md)

## Imports

- [`pi-host/src/json.ts`](json.ts.md)

## Imported by

- [`pi-host/src/catalog/entries.ts`](catalog/entries.ts.md)
- [`pi-host/src/host/local/delete-turn.ts`](host/local/delete-turn.ts.md)
- [`pi-host/src/server.ts`](server.ts.md)
- [`pi-host/src/supervisor/host.ts`](supervisor/host.ts.md)
- [`pi-host/src/supervisor/session.ts`](supervisor/session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withMediaHashes`](#interface-withMediaHashes) | function | ×2 | ×2 | `value` with the image blocks of every tool result replaced by media blocks, the same object when it has none. A tool… | `pi-host/src/media.ts:151-168` |
| [`forgetMedia`](#interface-forgetMedia) | function | ×1 | ×1 | Forget the base64 of `hashes`, then remove their stored images, each on its own, so nothing of them stays in memory and… | `pi-host/src/media.ts:123-135` |
| [`forgetRecent`](#interface-forgetRecent) | function | ×1 | ×1 | Drop the base64 of `hashes` from the map of recently stored images; their files stay. | `pi-host/src/media.ts:105-111` |
| [`handleMedia`](#interface-handleMedia) | function | ×1 | ×1 | `GET /media/&lt;sha256>`: the image with its hash as `ETag`, cacheable forever. Undefined for other routes. | `pi-host/src/media.ts:181-191` |
| [`isRemembered`](#interface-isRemembered) | function | ×0 | ×0 | True when the base64 of `hash` is still in the map of recently stored images. | `pi-host/src/media.ts:114-117` |
| [`mediaBytes`](#interface-mediaBytes) | function | ×0 | ×0 | The stored image's bytes and type, undefined for an unknown hash. | `pi-host/src/media.ts:171-178` |
| [`sniffImage`](#interface-sniffImage) | function | ×0 | ×0 | Raster image type from magic bytes, null for anything else. | `pi-host/src/media.ts:42-50` |
| [`useMediaDir`](#interface-useMediaDir) | function | ×0 | ×0 | Test hook: store in `dir` (undefined restores the default) and forget what was stored. | `pi-host/src/media.ts:30-35` |

<a id="interface-withMediaHashes"></a>

**`withMediaHashes`** · `pi-host/src/media.ts:151-168` · function · ×2 files · ×2 uses

```ts
export function withMediaHashes<T>(value: T): T
```

`value` with the image blocks of every tool result replaced by media blocks, the same object when it has none. A tool
result is a message of role `toolResult` or the `result` / `partialResult` of a `tool_execution_*` record. Images of
user prompts and custom messages stay as they are.

<a id="interface-forgetMedia"></a>

**`forgetMedia`** · `pi-host/src/media.ts:123-135` · function · ×1 files · ×1 uses

```ts
export function forgetMedia(hashes: readonly string[]): string[]
```

Forget the base64 of `hashes`, then remove their stored images, each on its own, so nothing of them stays in memory
and as little as possible on disk. Answers the hashes whose file could not be removed.

<a id="interface-forgetRecent"></a>

**`forgetRecent`** · `pi-host/src/media.ts:105-111` · function · ×1 files · ×1 uses

```ts
export function forgetRecent(hashes: ReadonlySet<string>): void
```

Drop the base64 of `hashes` from the map of recently stored images; their files stay.

<a id="interface-handleMedia"></a>

**`handleMedia`** · `pi-host/src/media.ts:181-191` · function · ×1 files · ×1 uses

```ts
export async function handleMedia(request: Request, url: URL): Promise<Response | undefined>
```

`GET /media/<sha256>`: the image with its hash as `ETag`, cacheable forever. Undefined for other routes.

<a id="interface-isRemembered"></a>

**`isRemembered`** · `pi-host/src/media.ts:114-117` · function · ×0 files · ×0 uses

```ts
export function isRemembered(hash: string): boolean
```

True when the base64 of `hash` is still in the map of recently stored images.

<a id="interface-mediaBytes"></a>

**`mediaBytes`** · `pi-host/src/media.ts:171-178` · function · ×0 files · ×0 uses

```ts
export async function mediaBytes(hash: string): Promise<{ bytes: Uint8Array<ArrayBuffer>; mimeType: string } | undefined>
```

The stored image's bytes and type, undefined for an unknown hash.

<a id="interface-sniffImage"></a>

**`sniffImage`** · `pi-host/src/media.ts:42-50` · function · ×0 files · ×0 uses

```ts
export function sniffImage(bytes: Uint8Array): string | null
```

Raster image type from magic bytes, null for anything else.

<a id="interface-useMediaDir"></a>

**`useMediaDir`** · `pi-host/src/media.ts:30-35` · function · ×0 files · ×0 uses

```ts
export function useMediaDir(dir: string | undefined): void
```

Test hook: store in `dir` (undefined restores the default) and forget what was stored.
