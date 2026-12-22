# `src/t3/sessionListing.ts`

Lists, searches, archives and pins sessions on the t3 fork, and looks up one session's summary.

Reads the fork's active shell snapshot over HTTP and the archived snapshot over RPC, then filters, sorts and pages them locally. Only top-level sessions are listed: a harness subagent's child thread is dropped before paging.

Consumes:
- GET /api/orchestration/shell
- RPC orchestration.getArchivedShellSnapshot, orchestration.getThreadProjection (fields runs), orchestration.searchThreads, orchestration.dispatchCommand (thread.archive/unarchive/pin/unpin)
- toSessionSummary from mapping.ts

Provides:
- list, search, archive, pin
- sessionSummary(wire, id): the summary getSession answers, not_found for an unknown thread; also used by nativeImport.ts resync
- CAPABILITIES: search, archive, pin

Invariants:
- A thread is a session only when worktreePath is not null and it is not deleted (isSessionThread)
- A thread with lineage.relationshipToParent "subagent" is never in list or search, but stays readable by id through getSession/transcript elsewhere
- Subagent threads are removed before filtering and paging, so they never shorten a page
- The workspace filter and search workspace scope compare thread.worktreePath to the given path exactly

Facts:
- A Claude subagent's child thread copies its parent's worktreePath, so only its lineage tells it apart
- The fork's orchestration.searchThreads already excludes subagent threads, side chats and workflow steps

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionSummary`](#interface-sessionSummary) | function | ×1 | ×1 | The summary `getSession` answers; rejects `not_found` for an unknown thread. | `src/t3/sessionListing.ts:113-118` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/sessionListing.ts:32` |
| [`archive`](#interface-archive) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:100-104` |
| [`list`](#interface-list) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:56-68` |
| [`pin`](#interface-pin) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:106-110` |
| [`search`](#interface-search) | function | ×0 | ×0 |  | `src/t3/sessionListing.ts:70-98` |

<a id="interface-sessionSummary"></a>

**`sessionSummary`** · `src/t3/sessionListing.ts:113-118` · function · ×1 files · ×1 uses

```ts
export async function sessionSummary(wire: Wire, id: string): Promise<SessionSummary>
```

The summary `getSession` answers; rejects `not_found` for an unknown thread.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/sessionListing.ts:32` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-archive"></a>

**`archive`** · `src/t3/sessionListing.ts:100-104` · function · ×0 files · ×0 uses

```ts
export async function archive(wire: Wire, id: SessionId, archived: boolean): Promise<void>
```

<a id="interface-list"></a>

**`list`** · `src/t3/sessionListing.ts:56-68` · function · ×0 files · ×0 uses

```ts
export async function list(wire: Wire, opts: ListOptions = {}): Promise<Page<SessionSummary>>
```

<a id="interface-pin"></a>

**`pin`** · `src/t3/sessionListing.ts:106-110` · function · ×0 files · ×0 uses

```ts
export async function pin(wire: Wire, id: SessionId, pinned: boolean): Promise<void>
```

<a id="interface-search"></a>

**`search`** · `src/t3/sessionListing.ts:70-98` · function · ×0 files · ×0 uses

```ts
export async function search(
  wire: Wire,
  query: string,
  opts: { workspace?: string; limit?: number } = {},
): Promise<SearchMatch[]>
```
