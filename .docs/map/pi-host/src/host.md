# `pi-host/src/host`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`local/`](host/local.md)          | ? |
| [`entries.ts`](host/entries.ts.md) | Pi session-file entry shape, user-prompt test and the parentId branch walk used by pi-host. |
| [`index.ts`](host/index.ts.md)     | The machine seam (M23): every machine-local action of pi-host goes through one `Host`. |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/supervisor/`](supervisor.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/catalog/`](catalog.md)
- [`pi-host/src/supervisor/`](supervisor.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Host`](host/index.ts.md#interface-Host) | interface | ×8 | ×24 |  | `pi-host/src/host/index.ts:168-227` |
| [`Profile`](host/index.ts.md#interface-Profile) | type | ×3 | ×4 | `coding`: the user's Pi; `document`: the user's Pi with a workbench chat's prompt, restricted on request (D4, D9,… | `pi-host/src/host/index.ts:35` |
| [`Entry`](host/entries.ts.md#interface-Entry) | type | ×2 | ×6 |  | `pi-host/src/host/entries.ts:8` |
| [`LocalHost`](host/local/index.ts.md#interface-LocalHost) | class | ×2 | ×2 |  | `pi-host/src/host/local/index.ts:173-303` |
| [`SessionMeta`](host/index.ts.md#interface-SessionMeta) | type | ×2 | ×4 | What a session file says about itself plus where it lives. | `pi-host/src/host/index.ts:72-97` |
| [`pathToRoot`](host/entries.ts.md#interface-pathToRoot) | function | ×2 | ×2 | Root-to-leaf path by `parentId`; a missing parent or a repeated id ends the walk. | `pi-host/src/host/entries.ts:16-26` |
| [`DeleteTurnRequest`](host/index.ts.md#interface-DeleteTurnRequest) | type | ×1 | ×1 | Remove the turn of the user prompt `entryId` (`turn`) or it and everything after it (`end`, an edit). `dryRun` answers… | `pi-host/src/host/index.ts:124` |
| [`DeleteTurnResult`](host/index.ts.md#interface-DeleteTurnResult) | type | ×1 | ×1 | `removedMedia`: content hashes of the range's tool images that neither a surviving entry nor another session file of… | `pi-host/src/host/index.ts:133-135` |
| [`FactoryState`](host/index.ts.md#interface-FactoryState) | type | ×1 | ×1 | A factory task's state as its session file last recorded it (a `factory-state` custom entry, `at` its timestamp).… | `pi-host/src/host/index.ts:69` |
| [`LastCache`](host/index.ts.md#interface-LastCache) | type | ×1 | ×1 | When the last answer that used a prompt cache ended (ISO) and through which Pi API. `written`: the lifetime the latest… | `pi-host/src/host/index.ts:104` |
| [`PROFILES`](host/index.ts.md#interface-PROFILES) | constant | ×1 | ×1 |  | `pi-host/src/host/index.ts:36` |
| [`PiChild`](host/index.ts.md#interface-PiChild) | interface | ×1 | ×1 | A Pi child's stdio, exit and signals; a `Bun.Subprocess` locally, a proxied pipe remotely. | `pi-host/src/host/index.ts:46-52` |
| [`PrivateState`](host/index.ts.md#interface-PrivateState) | type | ×1 | ×2 | `cacheRetention`: Pi's `PI_CACHE_RETENTION` when pi-host last started the session, absent for Pi's default (`short`). | `pi-host/src/host/index.ts:114` |
| [`SessionEntries`](host/index.ts.md#interface-SessionEntries) | type | ×1 | ×7 | A session file's entries (pi's `session-format.md` lines after the header) in append order, the last one the leaf. | `pi-host/src/host/index.ts:55` |
| [`SessionMatch`](host/index.ts.md#interface-SessionMatch) | type | ×1 | ×1 | One hit in a session: the `ordinal`th match (text order) in the entry's user or assistant text, with the text around it. | `pi-host/src/host/index.ts:155-163` |
| [`SessionUsage`](host/index.ts.md#interface-SessionUsage) | type | ×1 | ×1 | Tokens and dollars of a session's assistant answers plus the reviews a factory task recorded (`factory-review`, run in… | `pi-host/src/host/index.ts:110` |
| [`isPrompt`](host/entries.ts.md#interface-isPrompt) | function | ×1 | ×1 | True for a user message entry. | `pi-host/src/host/entries.ts:11-13` |

**`Host`** · `pi-host/src/host/index.ts:168-227` · interface · ×8 files · ×24 uses

```ts
export interface Host
```

**`Profile`** · `pi-host/src/host/index.ts:35` · type · ×3 files · ×4 uses

```ts
export type Profile
```

`coding`: the user's Pi; `document`: the user's Pi with a workbench chat's prompt, restricted on request (D4, D9,
`supervisor/profiles.ts`);
`sandboxed`: `coding` arguments in an Agents-in-a-box container that reaches models only through the gateway (C5).

**`Entry`** · `pi-host/src/host/entries.ts:8` · type · ×2 files · ×6 uses

```ts
export type Entry
```

**`LocalHost`** · `pi-host/src/host/local/index.ts:173-303` · class · ×2 files · ×2 uses

```ts
export class LocalHost implements Host
```

**`SessionMeta`** · `pi-host/src/host/index.ts:72-97` · type · ×2 files · ×4 uses

```ts
export type SessionMeta
```

What a session file says about itself plus where it lives.

**`pathToRoot`** · `pi-host/src/host/entries.ts:16-26` · function · ×2 files · ×2 uses

```ts
export function pathToRoot<T extends { id: string; parentId: string | null }>(entries: readonly T[], leafId: string | null): T[]
```

Root-to-leaf path by `parentId`; a missing parent or a repeated id ends the walk.

**`DeleteTurnRequest`** · `pi-host/src/host/index.ts:124` · type · ×1 files · ×1 uses

```ts
export type DeleteTurnRequest
```

Remove the turn of the user prompt `entryId` (`turn`) or it and everything after it (`end`, an edit). `dryRun` answers
the refusals without the lock and without writing.

**`DeleteTurnResult`** · `pi-host/src/host/index.ts:133-135` · type · ×1 files · ×1 uses

```ts
export type DeleteTurnResult
```

`removedMedia`: content hashes of the range's tool images that neither a surviving entry nor another session file of
the same cwd holds, for the media store and the backend's thumbnails to drop. `notRemoved`, only when a cleanup after
the rewrite failed: the pastes (`.pi/pastes/...`) and media hashes that could not be removed.
Refusals: `not_found` no session file, `unknown` no such entry, `not_prompt` / `off_branch` / `compacted` as
`removeTurn` (`local/turns.ts`), `locked` another holder has the file, `changed` it changed between read and rename.

**`FactoryState`** · `pi-host/src/host/index.ts:69` · type · ×1 files · ×1 uses

```ts
export type FactoryState
```

A factory task's state as its session file last recorded it (a `factory-state` custom entry, `at` its timestamp).
`state` is the factory's, unchecked: the factory owns the list of states.

**`LastCache`** · `pi-host/src/host/index.ts:104` · type · ×1 files · ×1 uses

```ts
export type LastCache
```

When the last answer that used a prompt cache ended (ISO) and through which Pi API. `written`: the lifetime the latest
cache write asked for, as far as Pi recorded it (`cacheWrite1h`, Anthropic and Bedrock): `long` for a 1 h write, `short`
for a write without one; absent when no answer wrote a cache.

**`PROFILES`** · `pi-host/src/host/index.ts:36` · constant · ×1 files · ×1 uses

```ts
export const PROFILES: readonly Profile[]
```

**`PiChild`** · `pi-host/src/host/index.ts:46-52` · interface · ×1 files · ×1 uses

```ts
export interface PiChild
```

A Pi child's stdio, exit and signals; a `Bun.Subprocess` locally, a proxied pipe remotely.

**`PrivateState`** · `pi-host/src/host/index.ts:114` · type · ×1 files · ×2 uses

```ts
export type PrivateState
```

`cacheRetention`: Pi's `PI_CACHE_RETENTION` when pi-host last started the session, absent for Pi's default (`short`).

**`SessionEntries`** · `pi-host/src/host/index.ts:55` · type · ×1 files · ×7 uses

```ts
export type SessionEntries
```

A session file's entries (pi's `session-format.md` lines after the header) in append order, the last one the leaf.

**`SessionMatch`** · `pi-host/src/host/index.ts:155-163` · type · ×1 files · ×1 uses

```ts
export type SessionMatch
```

One hit in a session: the `ordinal`th match (text order) in the entry's user or assistant text, with the text around it.

**`SessionUsage`** · `pi-host/src/host/index.ts:110` · type · ×1 files · ×1 uses

```ts
export type SessionUsage
```

Tokens and dollars of a session's assistant answers plus the reviews a factory task recorded (`factory-review`, run
in a child of its own). `input` counts cache reads and writes too: everything the models read.

**`isPrompt`** · `pi-host/src/host/entries.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function isPrompt(entry: { type?: unknown; message?: unknown }): boolean
```

True for a user message entry.
