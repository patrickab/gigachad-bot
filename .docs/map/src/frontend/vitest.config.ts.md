# `src/frontend/vitest.config.ts`

Configures the frontend's unit tests: simulated browser, shared setup file, time limit and import aliases.

Consumes:
- `vitest.setup.ts`, run before every test file
- The development backend's address in deploy/addresses.json

Provides:
- Test runs in jsdom with Vitest's functions available as globals
- `process.env.LOCAL_BACKEND_API_BASE` for the tests, which next.config.mjs inlines in the app

Invariants:
- The aliases match the paths in `tsconfig.json`, except framer-motion's, which only picks another build of the library
- The time limit per test (15 s) stays longer than a single wait inside a test, which `vitest.setup.ts` sets to 8 s

Facts:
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
| [`default`](#interface-default) | unknown | ×0 | ×0 |  | `src/frontend/vitest.config.ts:12-36` |

<a id="interface-default"></a>

**`default`** · `src/frontend/vitest.config.ts:12-36` · unknown · ×0 files · ×0 uses
