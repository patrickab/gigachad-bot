# `src/t3/sessionListing.ts`

Finding and organising sessions on the t3 fork: listing, search, archive and pin; native import is rejected.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/sessionListing.ts:31` |
| [`archive`](#interface-archive) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:96-100` |
| [`importNative`](#interface-importNative) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:108-110` |
| [`list`](#interface-list) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:52-64` |
| [`pin`](#interface-pin) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:102-106` |
| [`search`](#interface-search) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:66-94` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/sessionListing.ts:31` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-archive"></a>

**`archive`** · `src/t3/sessionListing.ts:96-100` · function · ×0 files · ×0 uses

```ts
export async function archive(wire: Wire, id: SessionId, archived: boolean): Promise<void>
```

<a id="interface-importNative"></a>

**`importNative`** · `src/t3/sessionListing.ts:108-110` · function · ×0 files · ×0 uses

```ts
export async function importNative(_wire: Wire, _input: { harness: HarnessId; path: string }): Promise<SessionSummary>
```

<a id="interface-list"></a>

**`list`** · `src/t3/sessionListing.ts:52-64` · function · ×0 files · ×0 uses

```ts
export async function list(wire: Wire, opts: ListOptions = {}): Promise<Page<SessionSummary>>
```

<a id="interface-pin"></a>

**`pin`** · `src/t3/sessionListing.ts:102-106` · function · ×0 files · ×0 uses

```ts
export async function pin(wire: Wire, id: SessionId, pinned: boolean): Promise<void>
```

<a id="interface-search"></a>

**`search`** · `src/t3/sessionListing.ts:66-94` · function · ×0 files · ×0 uses

```ts
export async function search(
  wire: Wire,
  query: string,
  opts: { workspace?: string; limit?: number } = {},
): Promise<SearchMatch[]>
```
