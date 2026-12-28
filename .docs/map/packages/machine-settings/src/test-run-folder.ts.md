# `packages/machine-settings/src/test-run-folder.ts`

Preload of `bun test` that gives each run its own temp folder and removes it with the processes left behind.

Consumes:
- `sh`, `tail` and `/proc`

Provides:
- A short `TMPDIR` that fits unix socket paths, removed however the run ends

Invariants:
- A process a test starts must get `process.env` passed on, or it is not found and ended

Facts:
- It lives in this workspace member because a factory release holds the members and the root's files, never `scripts/`
- A detached reaper also removes the folder, because Bun runs no exit handler; it finds processes by `TEST_RUN_FOLDER`, and killing the run's whole control group takes it along

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runFolder`](#interface-runFolder) | constant | ×0 | ×0 |  | `packages/machine-settings/src/test-run-folder.ts:71` |

<a id="interface-runFolder"></a>

**`runFolder`** · `packages/machine-settings/src/test-run-folder.ts:71` · constant · ×0 files · ×0 uses

```ts
export const runFolder
```
