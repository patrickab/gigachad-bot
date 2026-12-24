# `packages/agent-factory/src/pi/test-preload.ts`

Makes tests start faster by loading the Pi coding agent's library only when one of its functions is called

Loading that library takes 0.4 s of CPU time, more than all else a background process does in a test, and most never call it. This file is preloaded into each test run and each bun process a test starts, and stands in for the library until the first call.

Consumes:
- The installed `@earendil-works/pi-coding-agent` library

Provides:
- The library's own functions, loaded at the first call

Invariants:
- Only the functions listed in the file can be imported as values: add one here before the code under test imports it
- Keep the file's name: after a change to a `test-preload.ts`, which no test imports, `factory/gates.sh --affected` runs the test steps and packages the change reaches in full instead of narrowing them

Facts:
- The library's path is resolved before the replacement is registered, so that loading by path still gets the real library

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imported by

- [`packages/agent-factory/src/test-preload.ts`](../test-preload.ts.md)
