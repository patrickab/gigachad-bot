# `packages/harness-bridge/src/conformance/checkpoints.ts`

Conformance tests for checkpoints: listing them, rewinding a session to one, and forking a session.

Plays turns that write files and then checks the workspace, the checkpoint list and the transcript after a rewind or fork. The rewind it carries out leaves files as they are, so this suite does not prove that a rewind restores them.

Consumes:
- The subject's `writeFile` scenario, whose turns must each yield one checkpoint, and its `busy` scenario
- The capabilities `checkpoints`, `fork` and `fileRestore` of the subject's harness

Provides:
- Proof that a rewind without restoring files keeps the later turns' files, drops those turns from both the checkpoint list and the transcript and leaves the session idle
- Proof that a rewind during a running turn rejects `conflict` and changes nothing
- Proof that a fork names its source as parent and its turns never show in the source
- Proof that without `fileRestore` a file-restoring rewind, also the default one, rejects `unsupported` and changes nothing

Invariants:
- The tests on the shared session depend on their order: the rewind changes it, so checks of its original state must come before

State:
- One session with three file-writing turns, shared by the suite's tests

Facts:
- Fork runs on a session of its own because a fork may share its source's workspace
- The three setup turns run even where the harness declares no checkpoints, so the `writeFile` scenario must work for every subject
- The fork test also needs `checkpoints`; a harness with `fork` alone only gets the unknown-id checks here

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerCheckpointSuite`](#interface-registerCheckpointSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/checkpoints.ts:37-153` |

<a id="interface-registerCheckpointSuite"></a>

**`registerCheckpointSuite`** · `packages/harness-bridge/src/conformance/checkpoints.ts:37-153` · function · ×1 files · ×1 uses

```ts
export function registerCheckpointSuite(subject: ConformanceSubject): void
```
