# `src/frontend/vitest.setup.ts`

Prepares every frontend test: sets up the data layer, refuses connections, settles animations, resets shared state

Much of the frontend's state lives at module level and a test worker runs several files, so without the resets here one test's data would leak into the next. It also keeps tests off any running backend, gives them a `localStorage` held in memory, supplies browser functions that jsdom lacks and replaces its slow reading of element styles.

Consumes:
- The data layer's setup and resource modules and the browser platform it is configured with
- jsdom's default stylesheet naming neither `visibility` nor `opacity`

Provides:
- A configured data layer before a test file loads
- A `localStorage` kept in memory as a global, in the node environment too
- Local and session storage, shared resources and user settings cleared after each test, and rendered components unmounted
- Every socket connection of a test refused with `ECONNREFUSED`
- Animations that settle at once, as under reduced motion
- Stand-ins where jsdom lacks them, such as resize observation, media queries, scrolling, visibility, text measuring and object URLs: components need no guard for these

Invariants:
- The data layer's own files are imported, never its entry `@/lib/client`, which would bind it before a test's mock applies
- Testing Library is imported through its `pure` entry, so unmounting is registered here and runs before the resets
- The `localStorage` reset is registered before the other after-each hooks, so it runs after the unmount and the other resets
- `Element.prototype.animate` stays missing: framer-motion takes it as the sign that the browser runs animations

Facts:
- `Socket.prototype.connect` is replaced, so `fetch`, XHR and WebSocket requests a test did not stub fail instead of reaching a backend
- `localStorage` is defined here because, per the source comment, Node's own is undefined without a backing file and hides jsdom's
- The `localStorage` reset clears the in-memory instance, not a test's stub of the global
- The data layer is configured twice: before the test file loads, then again so a test's mock of the storage module takes effect
- The compile cache is flushed by hand after each file
- The stand-in resize observer never reports, everything counts as visible, and the only media query that matches is reduced motion
- A test's stub of a stand-in is undone after its file, not after the test

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md)
- [`src/frontend/lib/clientSetup.ts`](lib/clientSetup.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](lib/storage.ts.md)
