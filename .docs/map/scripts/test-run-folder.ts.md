# `scripts/test-run-folder.ts`

Gives every bun test run a temp folder of its own and removes it, with the processes the run left behind.

Without it, folders that tests create stay in /tmp, a memory file system whose inodes they can use up. The `bunfig.toml` of each folder with bun tests preloads it; the factory's own preload imports it.

Consumes:
- Linux's /proc, through which leftover processes are found by their environment, and a `tail` that knows `--pid`

Provides:
- A `bt-` folder as `TMPDIR`, removed after the tests (after each file with `--isolate`)
- A detached watcher that ends the processes the run left and removes the folder, also when the run was killed
- `Bun.spawn` and `Bun.spawnSync` that hand on the current environment by default

Invariants:
- A process a test starts must keep `TEST_RUN_FOLDER` in its environment, or the watcher does not end it
- Leftover processes end before the watcher removes the folder: a late write would bring it back
- Unix sockets in test homes must fit 108 bytes: a deeper home or a longer folder name needs a lower limit on the temp dir's length

State:
- One folder per preload, under the temp dir or, when that path is too long, under /tmp

Facts:
- A `--parallel --no-isolate` worker runs `afterAll` after each file and loads the next file before its hooks, so there only the watcher removes the folder; the worker is recognised by its command line
- `bun test` runs no `exit` handler
- A kill of the whole control group takes the watcher along; a folder inside a `factory/gates.sh` run's temp folder still goes with that run
- The watcher runs in a subshell whose parent ends at once: a `bun test --parallel` worker ends its descendants when it is done

## Directory

- [`scripts/`](../scripts.md)

## Imported by

- [`packages/agent-factory/src/test-preload.ts`](../packages/agent-factory/src/test-preload.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runFolder`](#interface-runFolder) | constant | ×1 | ×5 |  | `scripts/test-run-folder.ts:70` |

<a id="interface-runFolder"></a>

**`runFolder`** · `scripts/test-run-folder.ts:70` · constant · ×1 files · ×5 uses

```ts
export const runFolder
```
