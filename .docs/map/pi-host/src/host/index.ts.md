# `pi-host/src/host/index.ts`

The machine seam (M23): every machine-local action of pi-host goes through one `Host`.

## Directory

- [`pi-host/src/host/`](../host.md)

## Imported by

- [`pi-host/src/catalog/cache.ts`](../catalog/cache.ts.md)
- [`pi-host/src/catalog/entries.ts`](../catalog/entries.ts.md)
- [`pi-host/src/catalog/index.ts`](../catalog/index.ts.md)
- [`pi-host/src/catalog/sessions.ts`](../catalog/sessions.ts.md)
- [`pi-host/src/host/local/delete-turn.ts`](local/delete-turn.ts.md)
- [`pi-host/src/host/local/fork.ts`](local/fork.ts.md)
- [`pi-host/src/host/local/holders.ts`](local/holders.ts.md)
- [`pi-host/src/host/local/index.ts`](local/index.ts.md)
- [`pi-host/src/host/local/sandbox.ts`](local/sandbox.ts.md)
- [`pi-host/src/host/local/search.ts`](local/search.ts.md)
- [`pi-host/src/host/local/sessions.ts`](local/sessions.ts.md)
- [`pi-host/src/host/local/state.ts`](local/state.ts.md)
- [`pi-host/src/sidecar.ts`](../sidecar.ts.md)
- [`pi-host/src/supervisor/host.ts`](../supervisor/host.ts.md)
- [`pi-host/src/supervisor/index.ts`](../supervisor/index.ts.md)
- [`pi-host/src/supervisor/lock.ts`](../supervisor/lock.ts.md)
- [`pi-host/src/supervisor/profiles.ts`](../supervisor/profiles.ts.md)
- [`pi-host/src/supervisor/session.ts`](../supervisor/session.ts.md)
- [`pi-host/src/supervisor/spares.ts`](../supervisor/spares.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Host`](#interface-Host) | interface | ×9 | ×25 |  | `pi-host/src/host/index.ts:168-227` |
| [`SessionMeta`](#interface-SessionMeta) | type | ×5 | ×14 | What a session file says about itself plus where it lives. | `pi-host/src/host/index.ts:72-97` |
| [`Profile`](#interface-Profile) | type | ×4 | ×6 | `coding`: the user's Pi; `document`: the user's Pi with a workbench chat's prompt, restricted on request (D4, D9,… | `pi-host/src/host/index.ts:35` |
| [`DeleteTurnRequest`](#interface-DeleteTurnRequest) | type | ×3 | ×3 | Remove the turn of the user prompt `entryId` (`turn`) or it and everything after it (`end`, an edit). `dryRun` answers… | `pi-host/src/host/index.ts:124` |
| [`DeleteTurnResult`](#interface-DeleteTurnResult) | type | ×3 | ×3 | `removedMedia`: content hashes of the range's tool images that neither a surviving entry nor another session file of… | `pi-host/src/host/index.ts:133-135` |
| [`PiChild`](#interface-PiChild) | interface | ×3 | ×3 | A Pi child's stdio, exit and signals; a `Bun.Subprocess` locally, a proxied pipe remotely. | `pi-host/src/host/index.ts:46-52` |
| [`PrivateState`](#interface-PrivateState) | type | ×3 | ×6 | `cacheRetention`: Pi's `PI_CACHE_RETENTION` when pi-host last started the session, absent for Pi's default (`short`). | `pi-host/src/host/index.ts:114` |
| [`SessionEntries`](#interface-SessionEntries) | type | ×3 | ×9 | A session file's entries (pi's `session-format.md` lines after the header) in append order, the last one the leaf. | `pi-host/src/host/index.ts:55` |
| [`DeleteResult`](#interface-DeleteResult) | type | ×2 | ×2 |  | `pi-host/src/host/index.ts:118` |
| [`EndHolderOutcome`](#interface-EndHolderOutcome) | type | ×2 | ×2 | How a take-over ended: no holder, holder gone, or why it stays (`running` a turn, `unknown` state, still `alive`). | `pi-host/src/host/index.ts:60` |
| [`FactoryState`](#interface-FactoryState) | type | ×2 | ×3 | A factory task's state as its session file last recorded it (a `factory-state` custom entry, `at` its timestamp).… | `pi-host/src/host/index.ts:69` |
| [`ForkRequest`](#interface-ForkRequest) | type | ×2 | ×2 | The entry a fork ends at (inclusive) in a source session file; the source's leaf makes a clone. | `pi-host/src/host/index.ts:138` |
| [`ForkResult`](#interface-ForkResult) | type | ×2 | ×2 | Path of the new session file, or why there is none (`not_found`: no source session, `no_entry`: no such entry). | `pi-host/src/host/index.ts:141` |
| [`LastCache`](#interface-LastCache) | type | ×2 | ×4 | When the last answer that used a prompt cache ended (ISO) and through which Pi API. `written`: the lifetime the latest… | `pi-host/src/host/index.ts:104` |
| [`MoveResult`](#interface-MoveResult) | type | ×2 | ×2 |  | `pi-host/src/host/index.ts:116` |
| [`PROFILES`](#interface-PROFILES) | constant | ×2 | ×2 |  | `pi-host/src/host/index.ts:36` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×2 | ×3 | One session matching a search: where the best hit sits and the text around it. | `pi-host/src/host/index.ts:144-152` |
| [`SessionHolder`](#interface-SessionHolder) | type | ×2 | ×2 | A Pi process outside pi-host that holds a session; `running`: it is in a turn, undefined when its marker does not say… | `pi-host/src/host/index.ts:58` |
| [`SessionMatch`](#interface-SessionMatch) | type | ×2 | ×2 | One hit in a session: the `ordinal`th match (text order) in the entry's user or assistant text, with the text around it. | `pi-host/src/host/index.ts:155-163` |
| [`SessionMatchPage`](#interface-SessionMatchPage) | type | ×2 | ×3 | A session's best hits and how many it has in all. | `pi-host/src/host/index.ts:166` |
| [`SessionUsage`](#interface-SessionUsage) | type | ×2 | ×5 | Tokens and dollars of a session's assistant answers plus the reviews a factory task recorded (`factory-review`, run in… | `pi-host/src/host/index.ts:110` |
| [`LockResult`](#interface-LockResult) | type | ×1 | ×1 | A held lock is addressed by `lockId`; `busy` when another holder has the file. | `pi-host/src/host/index.ts:63` |
| [`SpawnRequest`](#interface-SpawnRequest) | type | ×1 | ×1 |  | `pi-host/src/host/index.ts:38-43` |

<a id="interface-Host"></a>

**`Host`** · `pi-host/src/host/index.ts:168-227` · interface · ×9 files · ×25 uses

```ts
export interface Host
```

<a id="interface-SessionMeta"></a>

**`SessionMeta`** · `pi-host/src/host/index.ts:72-97` · type · ×5 files · ×14 uses

```ts
export type SessionMeta
```

What a session file says about itself plus where it lives.

<a id="interface-Profile"></a>

**`Profile`** · `pi-host/src/host/index.ts:35` · type · ×4 files · ×6 uses

```ts
export type Profile
```

`coding`: the user's Pi; `document`: the user's Pi with a workbench chat's prompt, restricted on request (D4, D9,
`supervisor/profiles.ts`);
`sandboxed`: `coding` arguments in an Agents-in-a-box container that reaches models only through the gateway (C5).

<a id="interface-DeleteTurnRequest"></a>

**`DeleteTurnRequest`** · `pi-host/src/host/index.ts:124` · type · ×3 files · ×3 uses

```ts
export type DeleteTurnRequest
```

Remove the turn of the user prompt `entryId` (`turn`) or it and everything after it (`end`, an edit). `dryRun` answers
the refusals without the lock and without writing.

<a id="interface-DeleteTurnResult"></a>

**`DeleteTurnResult`** · `pi-host/src/host/index.ts:133-135` · type · ×3 files · ×3 uses

```ts
export type DeleteTurnResult
```

`removedMedia`: content hashes of the range's tool images that neither a surviving entry nor another session file of
the same cwd holds, for the media store and the backend's thumbnails to drop. `notRemoved`, only when a cleanup after
the rewrite failed: the pastes (`.pi/pastes/...`) and media hashes that could not be removed.
Refusals: `not_found` no session file, `unknown` no such entry, `not_prompt` / `off_branch` / `compacted` as
`removeTurn` (`local/turns.ts`), `locked` another holder has the file, `changed` it changed between read and rename.

<a id="interface-PiChild"></a>

**`PiChild`** · `pi-host/src/host/index.ts:46-52` · interface · ×3 files · ×3 uses

```ts
export interface PiChild
```

A Pi child's stdio, exit and signals; a `Bun.Subprocess` locally, a proxied pipe remotely.

<a id="interface-PrivateState"></a>

**`PrivateState`** · `pi-host/src/host/index.ts:114` · type · ×3 files · ×6 uses

```ts
export type PrivateState
```

`cacheRetention`: Pi's `PI_CACHE_RETENTION` when pi-host last started the session, absent for Pi's default (`short`).

<a id="interface-SessionEntries"></a>

**`SessionEntries`** · `pi-host/src/host/index.ts:55` · type · ×3 files · ×9 uses

```ts
export type SessionEntries
```

A session file's entries (pi's `session-format.md` lines after the header) in append order, the last one the leaf.

<a id="interface-DeleteResult"></a>

**`DeleteResult`** · `pi-host/src/host/index.ts:118` · type · ×2 files · ×2 uses

```ts
export type DeleteResult
```

<a id="interface-EndHolderOutcome"></a>

**`EndHolderOutcome`** · `pi-host/src/host/index.ts:60` · type · ×2 files · ×2 uses

```ts
export type EndHolderOutcome
```

How a take-over ended: no holder, holder gone, or why it stays (`running` a turn, `unknown` state, still `alive`).

<a id="interface-FactoryState"></a>

**`FactoryState`** · `pi-host/src/host/index.ts:69` · type · ×2 files · ×3 uses

```ts
export type FactoryState
```

A factory task's state as its session file last recorded it (a `factory-state` custom entry, `at` its timestamp).
`state` is the factory's, unchecked: the factory owns the list of states.

<a id="interface-ForkRequest"></a>

**`ForkRequest`** · `pi-host/src/host/index.ts:138` · type · ×2 files · ×2 uses

```ts
export type ForkRequest
```

The entry a fork ends at (inclusive) in a source session file; the source's leaf makes a clone.

<a id="interface-ForkResult"></a>

**`ForkResult`** · `pi-host/src/host/index.ts:141` · type · ×2 files · ×2 uses

```ts
export type ForkResult
```

Path of the new session file, or why there is none (`not_found`: no source session, `no_entry`: no such entry).

<a id="interface-LastCache"></a>

**`LastCache`** · `pi-host/src/host/index.ts:104` · type · ×2 files · ×4 uses

```ts
export type LastCache
```

When the last answer that used a prompt cache ended (ISO) and through which Pi API. `written`: the lifetime the latest
cache write asked for, as far as Pi recorded it (`cacheWrite1h`, Anthropic and Bedrock): `long` for a 1 h write, `short`
for a write without one; absent when no answer wrote a cache.

<a id="interface-MoveResult"></a>

**`MoveResult`** · `pi-host/src/host/index.ts:116` · type · ×2 files · ×2 uses

```ts
export type MoveResult
```

<a id="interface-PROFILES"></a>

**`PROFILES`** · `pi-host/src/host/index.ts:36` · constant · ×2 files · ×2 uses

```ts
export const PROFILES: readonly Profile[]
```

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `pi-host/src/host/index.ts:144-152` · type · ×2 files · ×3 uses

```ts
export type SearchMatch
```

One session matching a search: where the best hit sits and the text around it.

<a id="interface-SessionHolder"></a>

**`SessionHolder`** · `pi-host/src/host/index.ts:58` · type · ×2 files · ×2 uses

```ts
export type SessionHolder
```

A Pi process outside pi-host that holds a session; `running`: it is in a turn, undefined when its marker does not say (an older Pi).

<a id="interface-SessionMatch"></a>

**`SessionMatch`** · `pi-host/src/host/index.ts:155-163` · type · ×2 files · ×2 uses

```ts
export type SessionMatch
```

One hit in a session: the `ordinal`th match (text order) in the entry's user or assistant text, with the text around it.

<a id="interface-SessionMatchPage"></a>

**`SessionMatchPage`** · `pi-host/src/host/index.ts:166` · type · ×2 files · ×3 uses

```ts
export type SessionMatchPage
```

A session's best hits and how many it has in all.

<a id="interface-SessionUsage"></a>

**`SessionUsage`** · `pi-host/src/host/index.ts:110` · type · ×2 files · ×5 uses

```ts
export type SessionUsage
```

Tokens and dollars of a session's assistant answers plus the reviews a factory task recorded (`factory-review`, run
in a child of its own). `input` counts cache reads and writes too: everything the models read.

<a id="interface-LockResult"></a>

**`LockResult`** · `pi-host/src/host/index.ts:63` · type · ×1 files · ×1 uses

```ts
export type LockResult
```

A held lock is addressed by `lockId`; `busy` when another holder has the file.

<a id="interface-SpawnRequest"></a>

**`SpawnRequest`** · `pi-host/src/host/index.ts:38-43` · type · ×1 files · ×1 uses

```ts
export type SpawnRequest
```
