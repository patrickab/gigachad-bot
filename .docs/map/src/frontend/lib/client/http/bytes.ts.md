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
| [`fetchBytes`](#interface-fetchBytes) | function | ×6 | ×6 | The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError`… | `src/frontend/lib/client/http/bytes.ts:6-8` |

<a id="interface-fetchBytes"></a>

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:6-8` · function · ×6 files · ×6 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError` on a non-2xx.
