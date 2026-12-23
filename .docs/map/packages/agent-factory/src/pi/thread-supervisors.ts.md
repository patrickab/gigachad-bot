# `packages/agent-factory/src/pi/thread-supervisors.ts`

Delivers factory notices to bound supervisor threads as one wake line each, from the tool server process.

One notifier per supervisor binding file; the wake callback it is given is the tool server's supervisor-kit wake, so the session id is the binding file's name (the id grants.bind received). It never touches an Engine itself.

Consumes:
- supervisor binding files (tool-server.ts)
- notifier.ts

Provides:
- startThreadSupervisors({wake, onError})

Invariants:
- A wake line is one line of at most 500 chars; a failed wake is not retried

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](notifier.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:44-103` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:22-25` |

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/pi/thread-supervisors.ts:44-103` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors(options: ThreadSupervisorsOptions): { stop(): void }
```

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/pi/thread-supervisors.ts:22-25` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
