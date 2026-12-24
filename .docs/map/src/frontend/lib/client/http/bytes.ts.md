# `src/frontend/lib/client/http/bytes.ts`

Downloads the raw bytes behind a URL the backend handed out, such as a PDF, image or attachment.

Consumes:
- The layer's HTTP client, for its device header, offline retry and connection switch

Provides:
- The bytes as a blob, or an `ApiError` on a refused request

Facts:
- It is kept out of `api/` so a test that fakes the API still does real byte reads over its stubbed `fetch`
- Absolute, `blob:` and `data:` URLs are used as given; only root-relative paths resolve against the backend

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](request.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchBytes`](#interface-fetchBytes) | function | ×6 | ×6 | The bytes behind `url`; rejects with `ApiError` on a non-2xx. | `src/frontend/lib/client/http/bytes.ts:13-15` |

<a id="interface-fetchBytes"></a>

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:13-15` · function · ×6 files · ×6 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`; rejects with `ApiError` on a non-2xx.

`url` is absolute as given (asset and media URLs, also `blob:` and `data:`), never prefixed with the API base; a
root-relative backend path (`/api/assets/...`) resolves against the backend's root.
