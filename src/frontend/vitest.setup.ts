// Setup every vitest file runs first: jest-dom matchers, motion settled at once, the data layer set up with the browser's
// platform, per-test reset of session storage, shared resources and user settings, the jsdom gaps the app needs
// (`Range.getClientRects` for CodeMirror, object URLs, `Promise.withResolvers`, `CSS.escape`), and a cheaper `getComputedStyle`.
// - Also runs for test files in the node environment: without `window`, `document`, `sessionStorage` and the testing library
// - Imports the layer's own files, not `@/lib/client`: loading the barrel here would bind it before a test's `vi.mock`
// - Unmounts after each test and tells React per file that it is tested: Testing Library does both only as it loads, once per worker
// - Polyfills only fill what is missing. vitest.runner.ts undoes a test's stub of one after its file, not after the test
import { flushCompileCache } from "node:module"
import { Socket } from "node:net"
import { afterAll, afterEach, beforeAll, vi } from "vitest"
import { configureClient } from "@/lib/client/setup"
import { resetResources } from "@/lib/client/state/resource"
import { browserClientPlatform } from "@/lib/clientSetup"

let unmount: (() => void) | undefined
// Only with a document: loading the two libraries costs a test file without one more than all else here
if (typeof document !== "undefined") {
  await import("@testing-library/jest-dom/vitest")
  // `pure`: the main entry would register its unmounting here, which then runs after the resets below
  const { cleanup, configure } = await import("@testing-library/react/pure")
  // What the main entry does as it loads, which it does once per worker and not per file
  process.env.RTL_SKIP_AUTO_CLEANUP = "true"
  unmount = cleanup
  // `findBy*` and `waitFor` give up after 1 s by default: on a loaded machine that fails tests that are only slow
  configure({ asyncUtilTimeout: 8_000 })
}

// Vitest kills a worker after its last file, before Node would write what it compiled to the cache of vitest.config.ts
afterAll(() => flushCompileCache())

// No test reaches a backend: every connection of `fetch`, XHR and WebSocket ends in this method, stubs replace those above it
Socket.prototype.connect = function refuseConnection(this: Socket) {
  const refusal = Object.assign(new Error("connect ECONNREFUSED: tests open no connections"), { code: "ECONNREFUSED" })
  process.nextTick(() => this.destroy(refusal))
  return this
}

// Set up before the test file loads: some build backend URLs while collecting
configureClient(browserClientPlatform)
// Storage again once the test file is collected: this import resolves to the test's `vi.mock` of `@/lib/storage`
beforeAll(async () => {
  const { readStorage, writeStorage, removeStorage } = await import("@/lib/storage")
  configureClient({ ...browserClientPlatform, storage: { get: readStorage, set: writeStorage, remove: removeStorage } })
})

// jsdom has no layout or frame clock: motion runs as under reduced motion, so entering and leaving elements settle at once
// Set as the library loads: importing it here would cost every test file its load, also those without motion
vi.mock("framer-motion", async (importOriginal) => {
  const framerMotion = await importOriginal<typeof import("framer-motion")>()
  framerMotion.MotionGlobalConfig.skipAnimations = true
  return { ...framerMotion, useReducedMotion: () => true }
})

// Open tabs persist in sessionStorage, one test's tabs must not restore into the next
afterEach(() => { if (typeof sessionStorage !== "undefined") sessionStorage.clear() })
// Shared backend values live at module level, one test's values must not leak into the next
afterEach(resetResources)
// Per-user settings are module state too. Their reset is taken as a test loads them: importing them here would load the data
// layer for every test file. After `vi.resetModules` the mock still answers the first instance
let resetLoadedUserSettings = () => {}
vi.mock("@/lib/settings/userSettings", async (importOriginal) => {
  const userSettings = await importOriginal<typeof import("@/lib/settings/userSettings")>()
  resetLoadedUserSettings = userSettings.resetUserSettings
  return userSettings
})
afterEach(() => resetLoadedUserSettings())

// Registered last, so it runs before the resets above
if (unmount) {
  beforeAll(() => { Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true }) })
  afterEach(unmount)
}

// jsdom has no `CSS`. jest-dom's copy of this function adds itself as it loads, in a worker's first file only
if (typeof document !== "undefined") {
  // @ts-expect-error A package of jest-dom, without types
  const { default: escape } = await import("css.escape")
  globalThis.CSS ??= { escape } as typeof CSS
}

// jsdom has no layout: CodeMirror (the composer's editor) measures text ranges, which then have no boxes
if (typeof Range !== "undefined" && !Range.prototype.getClientRects) {
  // SAFETY: an empty array with `item` answers every read of a DOMRectList (length, index, iteration, item)
  Range.prototype.getClientRects = () => Object.assign([], { item: () => null }) as unknown as DOMRectList
}

/**
 * jsdom's `getComputedStyle`, with the properties role queries and `toBeVisible` read for every element made cheap.
 *
 * - jsdom matches its whole default stylesheet again after each DOM change
 * - Without a stylesheet of the page, `display` follows from what `displayKey` holds; `visibility` and `opacity` are only ever
 *   set inline, as the default stylesheet names neither
 * - Every other property, pseudo element or page with a stylesheet is answered by jsdom
 * - An inline `unset` of `visibility` or `opacity` is answered as `unset`, where jsdom answers the inherited or initial value
 */
function withCheapVisibility(computeStyle: typeof getComputedStyle): typeof getComputedStyle {
  const displays = new Map<string, string>()

  /** All that the default stylesheet's `display` rules select by, and the inline style. */
  function displayKey(element: Element): string {
    const attributes = ["hidden", "type", "open", "style"].map((name) => element.getAttribute(name))
    return JSON.stringify([element.localName, element.namespaceURI, element.parentElement?.localName, ...attributes])
  }

  function displayOf(element: Element): string {
    const key = displayKey(element)
    const display = displays.get(key) ?? computeStyle(element).display
    displays.set(key, display)
    return display
  }

  const inlineValue = (element: Element, property: string) => (element as HTMLElement).style?.getPropertyValue(property) ?? ""

  function visibilityOf(element: Element): string {
    for (let node: Element | null = element; node; node = node.parentElement) {
      const visibility = inlineValue(node, "visibility")
      if (visibility) return visibility
    }
    return "visible"
  }

  const cheapProperties = new Map<PropertyKey, (element: Element) => string>([
    ["display", displayOf],
    ["visibility", visibilityOf],
    ["opacity", (element) => inlineValue(element, "opacity")],
  ])

  return (element, pseudoElement) => {
    const isCheap = element instanceof Element && !pseudoElement && element.ownerDocument.styleSheets.length === 0
    if (!isCheap) return computeStyle(element, pseudoElement)

    let computed: CSSStyleDeclaration | undefined
    const jsdomStyle = () => (computed ??= computeStyle(element))
    const getPropertyValue = (name: string) => cheapProperties.get(name)?.(element) ?? jsdomStyle().getPropertyValue(name)
    return new Proxy({} as CSSStyleDeclaration, {
      get(_target, property) {
        if (property === "getPropertyValue") return getPropertyValue
        const cheapProperty = cheapProperties.get(property)
        if (cheapProperty) return cheapProperty(element)
        const value: unknown = Reflect.get(jsdomStyle(), property)
        return typeof value === "function" ? value.bind(jsdomStyle()) : value
      },
      has: (_target, property) => property in jsdomStyle(),
    })
  }
}
if (typeof window !== "undefined") window.getComputedStyle = withCheapVisibility(window.getComputedStyle)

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
