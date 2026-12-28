# `packages/agent-catalogues/src/marketplaces/download.ts`

Puts an offered agent or skill into a temp folder for the library, refusing what is incomplete or unsafe.

Consumes:
- The offer and a repository copy, or a fetch from the plugin's own repository

Provides:
- The content folder with its origin and a release that removes it

Invariants:
- A link that points outside the content refuses the whole

Facts:
- Git submodules are not fetched: one that holds a skill, or a plugin's agents, commands or skills, refuses the whole, others stay empty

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
| [`download`](#interface-download) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/download.ts:14-34` |

<a id="interface-download"></a>

**`download`** · `packages/agent-catalogues/src/marketplaces/download.ts:14-34` · function · ×1 files · ×1 uses

```ts
export async function download(offer: Offer, marketplaceCopy: string, signal?: AbortSignal): Promise<LoadedContent>
```
