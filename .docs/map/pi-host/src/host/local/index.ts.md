# `pi-host/src/host/local/index.ts`

`LocalHost`: the `Host` of the machine pi-host runs on (machine id `local`).

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/auth.ts`](../../auth.ts.md)
- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/delete-turn.ts`](delete-turn.ts.md)
- [`pi-host/src/host/local/env.ts`](env.ts.md)
- [`pi-host/src/host/local/files.ts`](files.ts.md)
- [`pi-host/src/host/local/fork.ts`](fork.ts.md)
- [`pi-host/src/host/local/holders.ts`](holders.ts.md)
- [`pi-host/src/host/local/lock.ts`](lock.ts.md)
- [`pi-host/src/host/local/paths.ts`](paths.ts.md)
- [`pi-host/src/host/local/sandbox.ts`](sandbox.ts.md)
- [`pi-host/src/host/local/search.ts`](search.ts.md)
- [`pi-host/src/host/local/sessions.ts`](sessions.ts.md)
- [`pi-host/src/host/local/state.ts`](state.ts.md)
- [`pi-host/src/host/local/watch.ts`](watch.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../../server.ts.md)
- [`pi-host/src/supervisor/index.ts`](../../supervisor/index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LocalHost`](#interface-LocalHost) | class | ×2 | ×2 |  | `pi-host/src/host/local/index.ts:173-303` |
| [`GATEWAY_EXTENSION`](#interface-GATEWAY_EXTENSION) | constant | ×0 | ×0 | pi-host's own extension registering the provider `gateway` in local children. | `pi-host/src/host/local/index.ts:168` |
| [`LocalHostOptions`](#interface-LocalHostOptions) | type | ×0 | ×0 |  | `pi-host/src/host/local/index.ts:55-70` |

<a id="interface-LocalHost"></a>

**`LocalHost`** · `pi-host/src/host/local/index.ts:173-303` · class · ×2 files · ×2 uses

```ts
export class LocalHost implements Host
```

<a id="interface-GATEWAY_EXTENSION"></a>

**`GATEWAY_EXTENSION`** · `pi-host/src/host/local/index.ts:168` · constant · ×0 files · ×0 uses

```ts
export const GATEWAY_EXTENSION
```

pi-host's own extension registering the provider `gateway` in local children.

<a id="interface-LocalHostOptions"></a>

**`LocalHostOptions`** · `pi-host/src/host/local/index.ts:55-70` · type · ×0 files · ×0 uses

```ts
export type LocalHostOptions
```
