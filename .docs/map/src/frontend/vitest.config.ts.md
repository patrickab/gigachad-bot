# `src/frontend/vitest.config.ts`

Configures the frontend's unit tests: simulated browser, setup file, time limit, compile cache and import aliases.

Consumes:
- `vitest.setup.ts`, run before every test file
- The development backend's address in deploy/addresses.json

Provides:
- Test runs in jsdom with Vitest's functions available as globals
- `process.env.LOCAL_BACKEND_API_BASE` for the tests, which next.config.mjs inlines in the app
- `process.env.NODE_COMPILE_CACHE` for the workers, unless it is already set: Node keeps the compiled code of jsdom and other packages in `node_modules/.cache/vitest-compile`

Invariants:
- The aliases match the paths in `tsconfig.json`, except framer-motion's, which only picks another build of the library
- The time limit per test (15 s) stays longer than a single wait inside a test, which `vitest.setup.ts` sets to 8 s
- Workers stay processes while the compile cache is on: with `pool: "threads"` and a cold cache Vitest timed out ending workers and the run hung for up to two minutes

Facts:
- The compile cache holds no transformed source of the app, and an edited package file is compiled again even when its size stays the same
- Vitest's own `experimental.fsModuleCache` is left off: its key covers a file's content and the config, not which file an import resolves to, so a newly added file that shadows another could be missed
- framer-motion resolves to its bundled CommonJS build because Node loads the ES build's several hundred files again for every test file
- The vmForks and vmThreads pools break tests: some files fail alone, others only after another file ran in the same worker
- Only `*.test.ts` and `*.test.tsx` files inside a `__tests__` folder are run; a test placed elsewhere is silently skipped
- The `agent-factory/*` aliases point at committed copies kept in step by `scripts/sync-factory-answers.sh`
- The time limit is generous so that a loaded machine does not fail tests that are only slow

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`deploy/addresses.json`](../../deploy/addresses.json.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×0 | ×0 |  | `src/frontend/vitest.config.ts:18-43` |

<a id="interface-default"></a>

**`default`** · `src/frontend/vitest.config.ts:18-43` · unknown · ×0 files · ×0 uses
