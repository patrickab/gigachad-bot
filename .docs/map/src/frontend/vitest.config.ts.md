# `src/frontend/vitest.config.ts`

Configures the frontend's unit tests: simulated browser, shared setup file and import aliases.

Consumes:
- `vitest.setup.ts`, run before every test file

Provides:
- Test runs in jsdom with Vitest's functions available as globals

Invariants:
- The aliases match the paths in `tsconfig.json`

Facts:
- Only `*.test.ts` and `*.test.tsx` files inside a `__tests__` folder are run; a test placed elsewhere is silently skipped
- The `agent-factory/*` aliases point at committed copies kept in step by `scripts/sync-factory-answers.sh`

## Directory

- [`src/frontend/`](../frontend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×0 | ×0 |  | `src/frontend/vitest.config.ts:8-27` |

<a id="interface-default"></a>

**`default`** · `src/frontend/vitest.config.ts:8-27` · unknown · ×0 files · ×0 uses
