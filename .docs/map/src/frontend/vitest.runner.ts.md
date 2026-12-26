# `src/frontend/vitest.runner.ts`

Test runner that lets frontend test files share a worker by undoing what each file changed before the next.

Loading jsdom, React and the other packages is most of what a frontend test file costs, so a worker is kept for many files. Each file still gets fresh modules of the app and its own mocks, and its changes to the simulated browser are reverted when it ends.

Consumes:
- Vitest's `TestRunner` hooks, and `isolate` turned off in `vitest.config.ts` so the worker is kept while the runner turns it on for its own loop

Provides:
- After a file: mocks, fake timers and stubbed globals and environment variables restored, timers cleared, waiting animation frames run, listeners on window, document and page elements removed, the page and storage emptied
- Changes to globals, classes, prototypes and a fixed list of browser objects undone, including additions
- A clean-up step that fails fails the file it belongs to, and the other files still run

Invariants:
- A test file must await what it starts: work still running when the file ends is not undone
- A global a test redefines must be `configurable: true`, else the clean-up fails the file

Facts:
- State inside a package is not undone: Node keeps packages loaded across files
- Tested by `__tests__/sharedWorker.test.ts`

## Directory

- [`src/frontend/`](../frontend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | class | ×0 | ×0 |  | `src/frontend/vitest.runner.ts:19-79` |

<a id="interface-default"></a>

**`default`** · `src/frontend/vitest.runner.ts:19-79` · class · ×0 files · ×0 uses

```ts
export default class SharedWorkerRunner extends TestRunner
```
