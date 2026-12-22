# `src/t3/nativeImport.ts`

Imports a Pi session file as an idle pi-bare session on a copy in the fork's Pi session store, and resyncs it later.

Import copies the file with a fresh header (id = new thread uuid, importedFrom = original resolved path), then dispatches `thread.create` with `importedNativeThread` naming the copy; the fork spawns Pi on the copy at the thread's first turn. Resync reads the copy and the original, answers refusals and the nothing-new case itself, and hands the original's missing entry lines unchanged to the fork's native-entries HTTP route, which appends them and adds run-less transcript items.

Consumes:
- Wire: `server.getConfig` (homeDirectory), `orchestration.dispatchCommand` thread.create
- sessionListing.ts sessionSummary: resync's session lookup (getThreadProjection, fields runs)
- HTTP POST /api/gigachad/threads/<id>/native-entries {expectedLastEntryId, lines}: 204 on success, else JSON {error: tag}
- Definitions PUT per thread id (agentDefinition.ts)

Provides:
- importNative(wire, input, context) -> SessionSummary
- resyncNative(wire, id, capabilitiesOf) -> ResyncResult
- CAPABILITIES (importSessions, resyncSessions) and per-harness unproven set naming both for claude-bare and codex-bare

Invariants:
- The given file is only read; the copy is `<home>/.pi/agent/sessions/--cwd--/<ts>_<threadId>.jsonl`
- thread.create carries `importedNativeThread.ref = {driver:"pi", nativeId: copyPath, strength:"strong"}`, no metadata, no historyOrigin
- worktreePath is the header cwd so the fork continues the copy instead of forking it
- A failed PUT or thread.create removes the copy
- Idempotent per resolved original path via copies' header `importedFrom`; the only link from copy to original is that header field
- Resync writes no file; the fork appends the lines byte for byte under the thread's lock
- Resync refusal order: unsupported / not_found, conflict running (by SessionSummary.status), invalid_input (no copy with importedFrom, unreadable original), conflict diverged (copy entry ids not a prefix of the original's), then 0 without calling the fork
- An entry is a line after the header that parses as a JSON object with a string id; matched by that id
- Fork refusal tags map: thread_not_found -> not_found, not_native_pi_import / native_session_missing -> invalid_input, thread_busy -> conflict running, native_session_diverged -> conflict diverged, anything else (also a non-JSON, non-object or tag-less body) -> unavailable; never retried

Facts:
- The transcript holds no item for the file's earlier messages: nothing at create or later adds them as fork turn items
- A copy with no entry cannot be resynced (invalid_input): the fork's guard needs the copy's last entry id
- Resynced items are run-less: their turn id encodes an empty run id, and the event stream delivers one item.added each

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/nativeImport.ts:57` |
| [`ImportContext`](#interface-ImportContext) | type | ×0 | ×0 | What the engine hands the import: its project lookup, its definitions and its per-harness capabilities. | `src/t3/nativeImport.ts:89-93` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 | Only Pi session files are imported. | `src/t3/nativeImport.ts:59-62` |
| [`importNative`](#interface-importNative) | function | ×0 | ×0 |  | `src/t3/nativeImport.ts:95-134` |
| [`resyncNative`](#interface-resyncNative) | function | ×0 | ×0 |  | `src/t3/nativeImport.ts:136-162` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/nativeImport.ts:57` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-ImportContext"></a>

**`ImportContext`** · `src/t3/nativeImport.ts:89-93` · type · ×0 files · ×0 uses

```ts
export type ImportContext
```

What the engine hands the import: its project lookup, its definitions and its per-harness capabilities.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/nativeImport.ts:59-62` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

Only Pi session files are imported.

<a id="interface-importNative"></a>

**`importNative`** · `src/t3/nativeImport.ts:95-134` · function · ×0 files · ×0 uses

```ts
export async function importNative(wire: Wire, input: ImportInput, context: ImportContext): Promise<SessionSummary>
```

<a id="interface-resyncNative"></a>

**`resyncNative`** · `src/t3/nativeImport.ts:136-162` · function · ×0 files · ×0 uses

```ts
export async function resyncNative(
  wire: Wire,
  id: SessionId,
  capabilitiesOf: HarnessCapabilities,
): Promise<ResyncResult>
```
