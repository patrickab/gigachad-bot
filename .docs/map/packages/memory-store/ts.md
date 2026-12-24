# `packages/memory-store/ts`

?

## Parent

- [`packages/memory-store/`](../memory-store.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`changelog/`](ts/changelog.md)        | ? |
| [`cli/`](ts/cli.md)                    | ? |
| [`log/`](ts/log.md)                    | ? |
| [`render/`](ts/render.md)              | ? |
| [`repo_map/`](ts/repo_map.md)          | ? |
| [`store/`](ts/store.md)                | ? |
| [`user_memory/`](ts/user_memory.md)    | ? |
| [`index.ts`](ts/index.ts.md)           | Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks. |
| [`lock.ts`](ts/lock.ts.md)             | File locks that let only one process at a time write to a memory store or log. |
| [`plugin-kit.ts`](ts/plugin-kit.ts.md) | The only door through which the repository map and user memory may use the memory-store core. |
| [`util.ts`](ts/util.ts.md)             | Shared basics of the memory-store library: its error type, tolerant JSON-lines reading and safe file writes. |

## Entry points

- [`packages/memory-store/ts/index.ts`](ts/index.ts.md) — The memory-store library, imported as `memory-store`
