# `pi-host/src/host/local`

?

## Parent

- [`pi-host/src/host/`](../host.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`delete-turn.ts`](local/delete-turn.ts.md) | Deleting a turn from a session file on this machine (conversation unification, wave pi/1): delete means gone from disk,… |
| [`env.ts`](local/env.ts.md)                 | The environment a local Pi child or the `agent-sandbox` CLI of a sandboxed one inherits (M6): an allowlist over… |
| [`files.ts`](local/files.ts.md)             | `@` completion candidates of a cwd on this machine (M7). |
| [`fork.ts`](local/fork.ts.md)               | Fork and clone of a session file the way Pi 1.5.2 writes them (`SessionManager.createBranchedSession`, D11). |
| [`holders.ts`](local/holders.ts.md)         | Holder markers: which session another Pi process holds (M28). Pi locks no session file, so every Pi that loads… |
| [`index.ts`](local/index.ts.md)             | `LocalHost`: the `Host` of the machine pi-host runs on (machine id `local`). |
| [`lock.ts`](local/lock.ts.md)               | One writer per session file (M1): an exclusive, non-blocking `flock(2)` held for a child's lifetime. |
| [`paths.ts`](local/paths.ts.md)             | Where Pi keeps session files on this machine, resolved the way Pi 1.5.2 does. |
| [`query.ts`](local/query.ts.md)             | Session search scoring (M24): query compilation, weighted field scores and match spans for snippets. |
| [`sandbox.ts`](local/sandbox.ts.md)         | The `sandboxed` spawn strategy (C4, C5): Pi in an Agents-in-a-box container through `agent-sandbox pi-rpc`, with the… |
| [`search.ts`](local/search.ts.md)           | Full-text search over this machine's live session transcripts (M24). |
| [`sessions.ts`](local/sessions.ts.md)       | Pi's JSONL session files on this machine: metadata scan, listing per cwd or across cwds, lookup by id, archive and… |
| [`state.ts`](local/state.ts.md)             | Private state sidecar files `&lt;session>.jsonl.gigachad.json` on this machine (M19, M20, C6). |
| [`turns.ts`](local/turns.ts.md)             | Removing a turn from a session file's entries (conversation unification, wave pi/1). |
| [`watch.ts`](local/watch.ts.md)             | Sessions-directory watcher (M25): reports session files written by anyone, the Pi TUI included, so lists update live,… |

## Imports from

- [`pi-host/src/`](../../src.md)
- [`pi-host/src/host/`](../host.md)
- [`pi-host/src/supervisor/`](../supervisor.md)

## Imported by

- [`pi-host/src/`](../../src.md)
- [`pi-host/src/supervisor/`](../supervisor.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LocalHost`](local/index.ts.md#interface-LocalHost) | class | ×2 | ×2 |  | `pi-host/src/host/local/index.ts:173-303` |

**`LocalHost`** · `pi-host/src/host/local/index.ts:173-303` · class · ×2 files · ×2 uses

```ts
export class LocalHost implements Host
```
