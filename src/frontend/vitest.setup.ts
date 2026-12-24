// Setup every vitest file runs first: jest-dom matchers, motion settled at once, the data layer set up with the browser's
// platform, per-test reset of session storage and shared resources, and the jsdom gaps the app needs
// (`Range.getClientRects` for CodeMirror, object URLs, `Promise.withResolvers`).
// - Imports the layer's own files, not `@/lib/client`: loading the barrel here would bind it before a test's `vi.mock`
// Polyfills only fill what is missing; a test that stubs one of them restores it itself.
import "@testing-library/jest-dom/vitest"
// `pure`: the main entry would register its unmounting here, which then runs after the resets below
import { configure } from "@testing-library/react/pure"
import { afterEach, beforeAll, vi } from "vitest"
import { MotionGlobalConfig } from "framer-motion"
import { configureClient } from "@/lib/client/setup"
import { resetResources } from "@/lib/client/state/resource"
import { browserClientPlatform } from "@/lib/clientSetup"

// `findBy*` and `waitFor` give up after 1 s by default: on a loaded machine that fails tests that are only slow
configure({ asyncUtilTimeout: 8_000 })

// Set up before the test file loads: some build backend URLs while collecting
configureClient(browserClientPlatform)
// Storage again once the test file is collected: this import resolves to the test's `vi.mock` of `@/lib/storage`
beforeAll(async () => {
  const { readStorage, writeStorage, removeStorage } = await import("@/lib/storage")
  configureClient({ ...browserClientPlatform, storage: { get: readStorage, set: writeStorage, remove: removeStorage } })
})

// jsdom has no layout or frame clock: motion runs as under reduced motion, so entering and leaving elements settle at once
MotionGlobalConfig.skipAnimations = true
vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  useReducedMotion: () => true,
}))

// Open tabs persist in sessionStorage, one test's tabs must not restore into the next
afterEach(() => { if (typeof sessionStorage !== "undefined") sessionStorage.clear() })
// Shared backend values live at module level, one test's values must not leak into the next
afterEach(resetResources)
// Per-user settings are module state too; imported late so a test's `vi.mock` of the data layer still applies
afterEach(async () => { (await import("@/lib/settings/userSettings")).resetUserSettings() })

// jsdom has no layout: CodeMirror (the composer's editor) measures text ranges, which then have no boxes
if (typeof Range !== "undefined" && !Range.prototype.getClientRects) {
  // SAFETY: an empty array with `item` answers every read of a DOMRectList (length, index, iteration, item)
  Range.prototype.getClientRects = () => Object.assign([], { item: () => null }) as unknown as DOMRectList
}

// jsdom has no object URLs: the composer shows an uploading file through one
if (!URL.createObjectURL) {
  let objectUrlCount = 0
  URL.createObjectURL = () => `blob:test/${objectUrlCount++}`
  URL.revokeObjectURL = () => {}
}

if (!Promise.withResolvers) {
  Promise.withResolvers = <T>() => {
    let resolve!: (value: T | PromiseLike<T>) => void
    let reject!: (reason?: unknown) => void
    const promise = new Promise<T>((resolvePromise, rejectPromise) => {
      resolve = resolvePromise
      reject = rejectPromise
    })
    return { promise, resolve, reject }
  }
}
