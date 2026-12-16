# `pi-host/src/catalog/cache.ts`

How long a provider likely keeps a session's prompt cached. Providers report no cache lifetime, and Pi sends a long…

## Directory

- [`pi-host/src/catalog/`](../catalog.md)

## Imports

- [`pi-host/src/host/index.ts`](../host/index.ts.md)

## Imported by

- [`pi-host/src/catalog/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cachedUntil`](#interface-cachedUntil) | function | ×1 | ×1 | Until when the cache of `last` likely stays warm (ISO): its end plus the lifetime. | `pi-host/src/catalog/cache.ts:25-29` |

<a id="interface-cachedUntil"></a>

**`cachedUntil`** · `pi-host/src/catalog/cache.ts:25-29` · function · ×1 files · ×1 uses

```ts
export function cachedUntil(last: LastCache, retention: string | undefined): string
```

Until when the cache of `last` likely stays warm (ISO): its end plus the lifetime.

- The latest cache write decides where Pi recorded its lifetime: 1 h for a 1 h write, the short one otherwise
- Else `retention` (what the session was started with) picks its API's long lifetime or the short one
