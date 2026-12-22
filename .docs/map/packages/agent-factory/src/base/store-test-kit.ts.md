# `packages/agent-factory/src/base/store-test-kit.ts`

Seeds and reads memory stores for tests in memory-store's on-disk format, synchronously, under a test's own root.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreSeed`](#interface-StoreSeed) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:10` |
| [`writeStore`](#interface-writeStore) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:27-39` |
| [`readStore`](#interface-readStore) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/store-test-kit.ts:50-69` |

<a id="interface-StoreSeed"></a>

**`StoreSeed`** · `packages/agent-factory/src/base/store-test-kit.ts:10` · type · ×1 files · ×1 uses

```ts
export type StoreSeed
```

<a id="interface-writeStore"></a>

**`writeStore`** · `packages/agent-factory/src/base/store-test-kit.ts:27-39` · function · ×1 files · ×1 uses

```ts
export function writeStore(root: string, store: string, data: StoreSeed): void
```

<a id="interface-readStore"></a>

**`readStore`** · `packages/agent-factory/src/base/store-test-kit.ts:50-69` · function · ×0 files · ×0 uses

```ts
export function readStore(root: string, store: string): StoreSeed
```
