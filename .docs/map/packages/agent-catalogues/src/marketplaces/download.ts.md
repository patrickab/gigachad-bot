# `packages/agent-catalogues/src/marketplaces/download.ts`

Puts what a marketplace offers into a folder of its own below the system's temp folder, ready for the library.

## Directory

- [`packages/agent-catalogues/src/marketplaces/`](../marketplaces.md)

## Imports

- [`packages/agent-catalogues/src/marketplaces/git.ts`](git.ts.md)
- [`packages/agent-catalogues/src/marketplaces/marketplace.ts`](marketplace.ts.md)
- [`packages/agent-catalogues/src/types.ts`](../types.ts.md)

## Imported by

- [`packages/agent-catalogues/src/marketplaces.ts`](../marketplaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`download`](#interface-download) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/download.ts:21-40` |

<a id="interface-download"></a>

**`download`** · `packages/agent-catalogues/src/marketplaces/download.ts:21-40` · function · ×1 files · ×1 uses

```ts
export async function download(offer: Offer, marketplaceCopy: string, signal?: AbortSignal): Promise<LoadedContent>
```
