# `src/frontend/vitest.setup.ts`

Prepares every frontend test: sets up the data layer, settles animations, resets shared state, fills jsdom gaps

Much of the frontend's state lives at module level and a test worker runs several files, so without the resets here one test's data would leak into the next. It also supplies browser functions that jsdom lacks and replaces its slow reading of element styles.

Consumes:
- The data layer's setup and resource modules and the browser platform it is configured with
- jsdom's default stylesheet naming neither `visibility` nor `opacity`

Provides:
- A configured data layer before a test file loads
- Session storage, shared resources and user settings cleared after each test, and rendered components unmounted
- Animations that settle at once, as under reduced motion
- Stand-ins for `CSS.escape`, text-range measuring, object URLs and `Promise.withResolvers` where missing

Invariants:
- The data layer's own files are imported, never its entry `@/lib/client`, which would bind it before a test's mock applies
- Testing Library is imported through its `pure` entry, so unmounting is registered here and runs before the resets

Facts:
- Nothing here stops a request a test did not stub: `vitest.config.ts` points the API base at the development backend's address
- The data layer is configured twice: before the test file loads, then again so a test's mock of the storage module takes effect
- The compile cache is flushed by hand after each file

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md)
- [`src/frontend/lib/clientSetup.ts`](lib/clientSetup.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](lib/storage.ts.md)
