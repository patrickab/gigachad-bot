# `packages/agent-factory/src/pi/test-preload.ts`

Makes tests start faster by loading a few large libraries only when one of their functions is called

Loading the Pi coding agent's library takes 0.4 s of CPU time, and Pi's terminal, model and JSON schema libraries about a third of what is left of a background process's start; most such processes call none of them. This file is preloaded into each test run and each bun process a test starts, and stands in for the libraries until the first use.

Consumes:
- The installed Pi libraries and the schema validator of the MCP SDK
- The exact import text `from "<library>"` in the few source files it rewrites

Provides:
- The libraries' own functions and classes, loaded at the first call, construction or property read, so `instanceof` and `extends` work

Invariants:
- Of the Pi coding agent's library only the listed functions can be imported as values: add one here before the code under test imports it
- A name newly imported from another library by one of the rewritten files must be added to that library's list
- Keep the file's name: after a change to a `test-preload.ts`, which no test imports, `factory/gates.sh --affected` runs the test steps and packages the change reaches in full instead of narrowing them

Facts:
- The Pi coding agent's library is replaced for every importer, the others only in our own listed files: libraries that import each other must get the real ones, with all their exports
- The import is rewritten while the file loads because Bun 1.4.5 did not call a plugin's `onResolve` for these package imports
- harness-bridge constructs its schema validator while it loads, so that class has a stand-in that waits for the first schema
- The libraries' paths are resolved before the replacement is registered, so that loading by path still gets the real library

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imported by

- [`packages/agent-factory/src/test-preload.ts`](../test-preload.ts.md)
