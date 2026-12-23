# `packages/memory-store/ts`

?

## Parent

- [`packages/memory-store/`](../memory-store.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`cli/`](ts/cli.md)                    | ? |
| [`log/`](ts/log.md)                    | ? |
| [`render/`](ts/render.md)              | ? |
| [`repo_map/`](ts/repo_map.md)          | ? |
| [`store/`](ts/store.md)                | ? |
| [`user_memory/`](ts/user_memory.md)    | ? |
| [`index.ts`](ts/index.ts.md)           | memory-store library entry. |
| [`lock.ts`](ts/lock.ts.md)             | Pid lock files for one writer process at a time per path, Linux only (/proc). |
| [`plugin-kit.ts`](ts/plugin-kit.ts.md) | The core surface memory-store's plugins (`ts/user_memory/`, `ts/repo_map/`) import, and the only one. |
| [`util.ts`](ts/util.ts.md)             | Shared helpers of the library: the one error class, tolerant JSON-lines parsing and atomic file writes. |
