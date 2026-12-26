# `genai-host/src/tools/publicFetch.ts`

`fetchPublic`: a GET that reaches the public internet only, for callers who may not read what this host can (chats).

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/tools/web.ts`](web.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchPublic`](#interface-fetchPublic) | function | ×1 | ×1 | GET `url`, following redirects; throws when a hop is no http(s) URL or leads to an address that is not public. | `genai-host/src/tools/publicFetch.ts:54-64` |
| [`isPublicAddress`](#interface-isPublicAddress) | function | ×0 | ×0 |  | `genai-host/src/tools/publicFetch.ts:28-34` |

<a id="interface-fetchPublic"></a>

**`fetchPublic`** · `genai-host/src/tools/publicFetch.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function fetchPublic(url: URL, headers: Record<string, string>, signal: AbortSignal, resolve: Resolve = resolveAll): Promise<Response>
```

GET `url`, following redirects; throws when a hop is no http(s) URL or leads to an address that is not public.

<a id="interface-isPublicAddress"></a>

**`isPublicAddress`** · `genai-host/src/tools/publicFetch.ts:28-34` · function · ×0 files · ×0 uses

```ts
export function isPublicAddress(address: string): boolean
```
