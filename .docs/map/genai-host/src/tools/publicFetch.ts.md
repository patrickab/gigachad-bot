# `genai-host/src/tools/publicFetch.ts`

Fetches a URL from public internet addresses only, so a caller cannot reach this machine or its networks through it.

It guards the web tool for callers who may not read what this host can, such as chats. Every redirect hop is resolved and checked anew.

Consumes:
- The host's DNS lookup and its current network interfaces

Provides:
- A GET that follows up to 10 redirects and throws on a hop that is not http(s) or not public
- The test of whether an IP address is public

Invariants:
- All addresses a name resolves to must be public, else the hop is refused
- The connection goes to the checked address, not the name, so a name that resolves differently a moment later gains nothing
- IPv6 is public only inside 2000::/3 minus reserved ranges, which also refuses addresses that embed an IPv4 one
- The networks of the host's own interfaces count as not public and are read at each check

Facts:
- Because it connects by address, it sets the Host header and TLS server name itself and turns keepalive off, as hosts of one CDN share addresses
- The caller's headers are sent again to every redirect target, also on another host

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/tools/web.ts`](web.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchPublic`](#interface-fetchPublic) | function | ×1 | ×1 | GET `url`, following redirects; throws when a hop is no http(s) URL or leads to an address that is not public. | `genai-host/src/tools/publicFetch.ts:52-62` |
| [`isPublicAddress`](#interface-isPublicAddress) | function | ×0 | ×0 |  | `genai-host/src/tools/publicFetch.ts:26-32` |

<a id="interface-fetchPublic"></a>

**`fetchPublic`** · `genai-host/src/tools/publicFetch.ts:52-62` · function · ×1 files · ×1 uses

```ts
export async function fetchPublic(url: URL, headers: Record<string, string>, signal: AbortSignal, resolve: Resolve = resolveAll): Promise<Response>
```

GET `url`, following redirects; throws when a hop is no http(s) URL or leads to an address that is not public.

<a id="interface-isPublicAddress"></a>

**`isPublicAddress`** · `genai-host/src/tools/publicFetch.ts:26-32` · function · ×0 files · ×0 uses

```ts
export function isPublicAddress(address: string): boolean
```
