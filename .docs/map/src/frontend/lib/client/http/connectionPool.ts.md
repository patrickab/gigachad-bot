# `src/frontend/lib/client/http/connectionPool.ts`

Which of the browser's connections requests go over, so that one that hangs on a dead connection is sent again over…

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/http/request.ts`](request.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](../state/resource.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](../streams/transports.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`currentConnectionPool`](#interface-currentConnectionPool) | function | ×5 | ×5 |  | `src/frontend/lib/client/http/connectionPool.ts:8-10` |
| [`leaveConnectionPool`](#interface-leaveConnectionPool) | function | ×5 | ×5 | Send later requests over a fresh connection. Does nothing when `pool` was left already. | `src/frontend/lib/client/http/connectionPool.ts:18-20` |
| [`isCredentialedPool`](#interface-isCredentialedPool) | function | ×2 | ×2 | Whether requests over `pool` carry credentials. | `src/frontend/lib/client/http/connectionPool.ts:13-15` |

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/http/connectionPool.ts:8-10` · function · ×5 files · ×5 uses

```ts
export function currentConnectionPool(): number
```

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/http/connectionPool.ts:18-20` · function · ×5 files · ×5 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection. Does nothing when `pool` was left already.

<a id="interface-isCredentialedPool"></a>

**`isCredentialedPool`** · `src/frontend/lib/client/http/connectionPool.ts:13-15` · function · ×2 files · ×2 uses

```ts
export function isCredentialedPool(pool: number): boolean
```

Whether requests over `pool` carry credentials.
