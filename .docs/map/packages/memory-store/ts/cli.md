# `packages/memory-store/ts/cli`

The `memory-store` command line tool, with which agents create, list, read and change their file-based memory.

It makes the memory usable from any shell. Each call parses its arguments, makes one call into the store library and prints the result. When a batch of changes partly fails, the successful ones stay applied and the exit code reports the failure. Calls of `memory-store exploration` are handed over whole to the exploration plugin, which has its own options and usage text.

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                        | Description |
| --------------------------- | --- |
| [`main.ts`](cli/main.ts.md) | The `memory-store` command, with which agents create, list, read and change their file-based memory. |

## Entry points

- [`packages/memory-store/ts/cli/main.ts`](cli/main.ts.md) — The `memory-store` command

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
- [`packages/memory-store/ts/exploration/`](exploration.md)
- [`packages/memory-store/ts/store/`](store.md)
