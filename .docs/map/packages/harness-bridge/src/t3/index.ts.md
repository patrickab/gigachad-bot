# `packages/harness-bridge/src/t3/index.ts`

Entry `harness-bridge/t3`: connects to a local t3 fork server and answers it as the contract's `Engine`. Provides…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`connectT3`](#interface-connectT3) | function | ×0 | ×0 | Rejects `unauthorized` for a refused token and `unavailable` for a server that cannot be reached. | `packages/harness-bridge/src/t3/index.ts:11-14` |

<a id="interface-connectT3"></a>

**`connectT3`** · `packages/harness-bridge/src/t3/index.ts:11-14` · function · ×0 files · ×0 uses

```ts
export async function connectT3(options: { url: string; token: string }): Promise<Engine>
```

Rejects `unauthorized` for a refused token and `unavailable` for a server that cannot be reached.
