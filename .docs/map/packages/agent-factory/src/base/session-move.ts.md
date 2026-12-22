# `packages/agent-factory/src/base/session-move.ts`

A pi session works in its own folder: a symlink beside its session file, pointed at the pi-slot it runs in. Pi keeps…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](../pool/pi-slot-host-runner.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`moveSession`](#interface-moveSession) | function | ×3 | ×3 | Points the session's folder at `slotDir`. Its file (null before its first run) is rewritten, atomically, only where it… | `packages/agent-factory/src/base/session-move.ts:29-40` |
| [`sessionFolder`](#interface-sessionFolder) | constant | ×3 | ×4 | The folder the session works in: its header's cwd. | `packages/agent-factory/src/base/session-move.ts:14` |
| [`lastSlotDir`](#interface-lastSlotDir) | constant | ×2 | ×3 | The slot folder the session ran in last, null before its first run. | `packages/agent-factory/src/base/session-move.ts:17` |
| [`rewriteSessionPaths`](#interface-rewriteSessionPaths) | function | ×0 | ×0 | Replaces `fromDir` by `toDir` wherever `fromDir` stands as a whole path prefix. | `packages/agent-factory/src/base/session-move.ts:20-23` |

<a id="interface-moveSession"></a>

**`moveSession`** · `packages/agent-factory/src/base/session-move.ts:29-40` · function · ×3 files · ×3 uses

```ts
export async function moveSession(session: Session, sessionFile: string | null, slotDir: string): Promise<void>
```

Points the session's folder at `slotDir`. Its file (null before its first run) is rewritten, atomically, only where it
names a slot no longer behind the folder: a header from before session folders, a resolved path in a tool's output.

<a id="interface-sessionFolder"></a>

**`sessionFolder`** · `packages/agent-factory/src/base/session-move.ts:14` · constant · ×3 files · ×4 uses

```ts
export const sessionFolder
```

The folder the session works in: its header's cwd.

<a id="interface-lastSlotDir"></a>

**`lastSlotDir`** · `packages/agent-factory/src/base/session-move.ts:17` · constant · ×2 files · ×3 uses

```ts
export const lastSlotDir
```

The slot folder the session ran in last, null before its first run.

<a id="interface-rewriteSessionPaths"></a>

**`rewriteSessionPaths`** · `packages/agent-factory/src/base/session-move.ts:20-23` · function · ×0 files · ×0 uses

```ts
export function rewriteSessionPaths(text: string, fromDir: string, toDir: string): string
```

Replaces `fromDir` by `toDir` wherever `fromDir` stands as a whole path prefix.
