# `packages/harness-bridge/src/t3/sessionListing.ts`

Finding and organising sessions on the t3 fork: listing, search, archive and pin.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/nativeImport.ts`](nativeImport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionSummary`](#interface-sessionSummary) | function | ×1 | ×1 | The summary `getSession` answers; rejects `not_found` for an unknown thread. | `packages/harness-bridge/src/t3/sessionListing.ts:113-118` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionListing.ts:32` |
| [`archive`](#interface-archive) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionListing.ts:100-104` |
| [`list`](#interface-list) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionListing.ts:56-68` |
| [`pin`](#interface-pin) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionListing.ts:106-110` |
| [`search`](#interface-search) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/sessionListing.ts:70-98` |

<a id="interface-sessionSummary"></a>

**`sessionSummary`** · `packages/harness-bridge/src/t3/sessionListing.ts:113-118` · function · ×1 files · ×1 uses

```ts
export async function sessionSummary(wire: Wire, id: string): Promise<SessionSummary>
```

The summary `getSession` answers; rejects `not_found` for an unknown thread.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/sessionListing.ts:32` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-archive"></a>

**`archive`** · `packages/harness-bridge/src/t3/sessionListing.ts:100-104` · function · ×0 files · ×0 uses

```ts
export async function archive(wire: Wire, id: SessionId, archived: boolean): Promise<void>
```

<a id="interface-list"></a>

**`list`** · `packages/harness-bridge/src/t3/sessionListing.ts:56-68` · function · ×0 files · ×0 uses

```ts
export async function list(wire: Wire, opts: ListOptions = {}): Promise<Page<SessionSummary>>
```

<a id="interface-pin"></a>

**`pin`** · `packages/harness-bridge/src/t3/sessionListing.ts:106-110` · function · ×0 files · ×0 uses

```ts
export async function pin(wire: Wire, id: SessionId, pinned: boolean): Promise<void>
```

<a id="interface-search"></a>

**`search`** · `packages/harness-bridge/src/t3/sessionListing.ts:70-98` · function · ×0 files · ×0 uses

```ts
export async function search(
  wire: Wire,
  query: string,
  opts: { workspace?: string; limit?: number } = {},
): Promise<SearchMatch[]>
```
