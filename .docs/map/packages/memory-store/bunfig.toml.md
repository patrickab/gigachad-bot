# `packages/memory-store/bunfig.toml`

Makes the memory-store package's `bun test` runs use a temp folder of their own, removed with the run.

Consumes:
- `test-run-folder.ts` of the machine-settings package, preloaded by relative path

Provides:
- The test preload of this package

Facts:
- The preload is named by a relative path into the sibling package, not by its package name: moving that file breaks this line

## Directory

- [`packages/memory-store/`](../memory-store.md)
