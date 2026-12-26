# `src/frontend/vitest.setup.ts`

Prepares every frontend test: sets up the data layer, disables animations, resets shared state, fills jsdom gaps.

Much of the frontend's state lives at module level, so without the resets here one test's data would leak into the next. It also supplies browser functions that jsdom, the simulated browser, lacks, and replaces its slow reading of element styles.

Consumes:
- The data layer's setup and resource modules and the browser platform it is configured with
- jsdom's default stylesheet naming neither `visibility` nor `opacity`, and choosing `display` only by element, parent, `hidden`, `type` and `open`
- The compile cache that `vitest.config.ts` turns on for the workers

Provides:
- A configured data layer before a test file loads
- Session storage, shared resources and user settings cleared after each test
- Animations that settle at once, as under reduced motion
- In files with a document, the jest-dom matchers and Testing Library waits (`findBy*`, `waitFor`) that give up only after 8 seconds unless a test names its own limit, so a loaded machine does not fail slow tests; Vitest's own `vi.waitFor` is not covered
- Stand-ins for text-range measuring, object URLs and `Promise.withResolvers` where missing
- A `getComputedStyle` that answers `display`, `visibility` and `opacity` without matching jsdom's default stylesheet each time
- The compile cache written after each test file

Invariants:
- The data layer's own files are imported, never its entry `@/lib/client`: loading that here would bind it before a test's mock applies
- Testing Library is imported through its `pure` entry: the main one would register its unmounting here, which then runs after the resets
- Every static import here is loaded again for each test file: framer-motion and the user settings are reached only inside their mocks, for the tests that use them, and jest-dom and Testing Library only when there is a document
- It runs without a DOM too: some test files use the node environment, and those have no jest-dom matchers

Facts:
- The compile cache is flushed by hand because Vitest kills most workers before Node writes it at exit: without the flush it took about four runs to fill
- Animations are switched off inside the framer-motion mock: a test that mocks framer-motion itself has to switch them off too
- The user settings are wrapped in a mock only to get hold of their reset: a test that mocks them itself resets them itself, and after `vi.resetModules` the first instance is still answered
- The cheap `getComputedStyle` steps aside for jsdom's once the page has a stylesheet, for pseudo elements and for every other property
- An inline `unset` of `visibility` or `opacity` is answered as `unset`, where jsdom answers the inherited or initial value
- The style object it returns reads the element when a property is read, while jsdom's own is a snapshot
- The data layer is configured twice: early, because some tests build backend addresses while they are collected, and again so a test's mock of the storage module takes effect
- A test that stubs one of the stand-ins has to restore it itself
- It relies on each test file getting a fresh worker: nothing here unmounts rendered components, restores stubbed globals or real timers, or clears localStorage and the document between files
- With `isolate: false` the `getComputedStyle` wrapper would wrap itself once per file, and the user-settings reset would be lost after the first file that loaded the settings, because the mock factory does not run again for cached importers

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md)
- [`src/frontend/lib/clientSetup.ts`](lib/clientSetup.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](lib/storage.ts.md)
