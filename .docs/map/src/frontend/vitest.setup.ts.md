# `src/frontend/vitest.setup.ts`

Prepares every frontend test: sets up the data layer, disables animations, resets shared state, fills jsdom gaps.

Much of the frontend's state lives at module level, so without the resets here one test's data would leak into the next. It also supplies browser functions that jsdom, the simulated browser, lacks.

Consumes:
- The data layer's setup and resource modules and the browser platform it is configured with

Provides:
- A configured data layer before a test file loads
- Session storage, shared resources and user settings cleared after each test
- Animations that settle at once, as under reduced motion
- Waits inside a test that give up only after 8 seconds, so a loaded machine does not fail slow tests
- Stand-ins for text-range measuring, object URLs and `Promise.withResolvers` where missing

Invariants:
- The data layer's own files are imported, never its entry `@/lib/client`: loading that here would bind it before a test's mock applies
- Testing Library is imported through its `pure` entry: the main one would register its unmounting here, which then runs after the resets
- Every static import here is loaded again for each test file: framer-motion and the user settings are reached only inside their mocks, for the tests that use them
- It runs without a DOM too: some test files use the node environment

Facts:
- Animations are switched off inside the framer-motion mock: a test that mocks framer-motion itself has to switch them off too
- The user settings are wrapped in a mock only to get hold of their reset: a test that mocks them itself resets them itself, and after `vi.resetModules` the first instance is still answered
- jsdom's `getComputedStyle` is about 6 % of the CPU time of files querying by role; answering `display`, `visibility` and `opacity` from a cache saved only 2 %, not worth imitating jsdom
- The data layer is configured twice: early, because some tests build backend addresses while they are collected, and again so a test's mock of the storage module takes effect
- A test that stubs one of the stand-ins has to restore it itself

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md)
- [`src/frontend/lib/clientSetup.ts`](lib/clientSetup.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](lib/storage.ts.md)
