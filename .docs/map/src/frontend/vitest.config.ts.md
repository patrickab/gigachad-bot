# `src/frontend/vitest.config.ts`

Configures the frontend's unit tests: simulated browser, workers shared between test files, compile cache, aliases.

Test files share worker processes, which load the simulated browser (jsdom) and the packages once, while a custom runner keeps the files apart. With a worker per file (`--isolate`) the suite takes several times the CPU; that mode serves to tell whether a failure comes from sharing.

Consumes:
- `vitest.runner.ts`, which restores what a test file changed before the next one runs in the same worker
- `vitest.setup.ts`, run before every test file
- The development backend's address in deploy/addresses.json

Provides:
- Test runs in jsdom with Vitest's functions available as globals
- `process.env.LOCAL_BACKEND_API_BASE` for the tests
- `process.env.NODE_COMPILE_CACHE` for the workers, unless already set: Node keeps the compiled code of packages in `node_modules/.cache/vitest-compile`
- Files of the node environment run after those of jsdom, since a worker is kept only for a next file of the same environment

Invariants:
- The `agent-factory/*` aliases point at committed copies kept in step by `scripts/sync-factory-answers.sh`
- Workers stay processes while the compile cache is on: threads that write to it hang when they end

Facts:
- The compile cache holds no transformed source of the app
- Vitest's `experimental.fsModuleCache` is off: in Vitest 4.1 its key covers a file's id, content and config, while the cached code holds resolved import paths, so a newly added file that shadows an import target would not be picked up
- A file opts into the node environment by the text `@vitest-environment node`, which the sequencer searches for
- Only `*.test.ts(x)` files inside a `__tests__` folder run; a test placed elsewhere is silently skipped
- framer-motion resolves to its bundled CommonJS build because Node loads the ES build's several hundred files again for every test file
- The 15 s limit per test stays longer than a single wait inside a test (`vitest.setup.ts`)

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`deploy/addresses.json`](../../deploy/addresses.json.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×0 | ×0 |  | `src/frontend/vitest.config.ts:31-59` |

<a id="interface-default"></a>

**`default`** · `src/frontend/vitest.config.ts:31-59` · unknown · ×0 files · ×0 uses
