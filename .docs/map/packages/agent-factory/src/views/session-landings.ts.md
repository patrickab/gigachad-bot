# `packages/agent-factory/src/views/session-landings.ts`

Collects what one session landed, newest first, each with its changelog text: its merged waves and workspaces.

It answers the `repos.landings` action, which the session log shows.

Consumes:
- The folds and event logs of the waves the session declared
- The workspaces the session's thread landed and their git commits

Provides:
- Per landing: time, repository, title, changelog text in Markdown, commit and the wave's id and tag, or null for the session's own work
- Landings of every repository for all ids the session is known by

Facts:
- Only waves at stage `merged` appear; cancelled and unfinished ones do not
- A workspace whose commit is gone keeps its own title and creation time

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionLandings`](#interface-sessionLandings) | function | ×1 | ×1 | Newest first; `origins`: the ids the session is known by, its thread's and its harness's own, which may be the same. | `packages/agent-factory/src/views/session-landings.ts:11-14` |

<a id="interface-sessionLandings"></a>

**`sessionLandings`** · `packages/agent-factory/src/views/session-landings.ts:11-14` · function · ×1 files · ×1 uses

```ts
export async function sessionLandings(origins: readonly string[]): Promise<SessionLanding[]>
```

Newest first; `origins`: the ids the session is known by, its thread's and its harness's own, which may be the same.
