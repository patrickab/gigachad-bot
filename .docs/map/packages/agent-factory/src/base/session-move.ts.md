# `packages/agent-factory/src/base/session-move.ts`

Lets a Pi agent session resume in another work folder without losing its prompt cache.

Agents run in pi-slot folders and may come back in a different one. Each session therefore works in a symlink beside its session file that points to the current slot: Pi keeps the unresolved path in its prompt, so the prompt and the provider's cache survive the move.

Consumes:
- Pi's session file, whose first line is a header naming the working folder

Provides:
- The stable folder path of a session and the slot it last ran in
- Pointing that folder at a new slot and rewriting slot paths left in the session file
- Removing the link when a session leaves its slot, so that what still runs there fails instead of reaching the next holder

Invariants:
- A path is replaced only where it stands as a whole prefix, so `slot-1` never matches inside `slot-10`
- Both the symlink and the session file are replaced atomically

State:
- `<session dir>/<session id>.cwd`, a symlink to the current slot

Facts:
- The path pattern also accepts a match right after a JSON escape such as `\n`, because paths appear inside escaped strings
- The session file is left untouched when no stale path is in it

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lastSlotDir`](#interface-lastSlotDir) | constant | ×2 | ×3 | The slot folder the session ran in last, null before its first run. | `packages/agent-factory/src/base/session-move.ts:17` |
| [`moveSession`](#interface-moveSession) | function | ×2 | ×2 | Points the session's folder at `slotDir`. Its file (null before its first run) is rewritten, atomically, only where it… | `packages/agent-factory/src/base/session-move.ts:32-43` |
| [`sessionFolder`](#interface-sessionFolder) | constant | ×2 | ×3 | The folder the session works in: its header's cwd. | `packages/agent-factory/src/base/session-move.ts:14` |
| [`leaveSlot`](#interface-leaveSlot) | constant | ×1 | ×1 | Leaves the session's folder pointing nowhere: what still runs in it fails instead of reaching the slot's next holder. | `packages/agent-factory/src/base/session-move.ts:26` |
| [`rewriteSessionPaths`](#interface-rewriteSessionPaths) | function | ×0 | ×0 | Replaces `fromDir` by `toDir` wherever `fromDir` stands as a whole path prefix. | `packages/agent-factory/src/base/session-move.ts:20-23` |

<a id="interface-lastSlotDir"></a>

**`lastSlotDir`** · `packages/agent-factory/src/base/session-move.ts:17` · constant · ×2 files · ×3 uses

```ts
export const lastSlotDir
```

The slot folder the session ran in last, null before its first run.

<a id="interface-moveSession"></a>

**`moveSession`** · `packages/agent-factory/src/base/session-move.ts:32-43` · function · ×2 files · ×2 uses

```ts
export async function moveSession(session: Session, sessionFile: string | null, slotDir: string): Promise<void>
```

Points the session's folder at `slotDir`. Its file (null before its first run) is rewritten, atomically, only where it
names a slot no longer behind the folder: a header from before session folders, a resolved path in a tool's output.

<a id="interface-sessionFolder"></a>

**`sessionFolder`** · `packages/agent-factory/src/base/session-move.ts:14` · constant · ×2 files · ×3 uses

```ts
export const sessionFolder
```

The folder the session works in: its header's cwd.

<a id="interface-leaveSlot"></a>

**`leaveSlot`** · `packages/agent-factory/src/base/session-move.ts:26` · constant · ×1 files · ×1 uses

```ts
export const leaveSlot
```

Leaves the session's folder pointing nowhere: what still runs in it fails instead of reaching the slot's next holder.

<a id="interface-rewriteSessionPaths"></a>

**`rewriteSessionPaths`** · `packages/agent-factory/src/base/session-move.ts:20-23` · function · ×0 files · ×0 uses

```ts
export function rewriteSessionPaths(text: string, fromDir: string, toDir: string): string
```

Replaces `fromDir` by `toDir` wherever `fromDir` stands as a whole path prefix.
