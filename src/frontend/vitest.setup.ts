import "@testing-library/jest-dom/vitest"
import { afterEach, vi } from "vitest"
import { MotionGlobalConfig } from "framer-motion"
import { resetResources } from "@/lib/resource"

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
