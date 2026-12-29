// Setup of every vitest file, also in the node environment: jest-dom matchers, motion settled at once, the data layer on
// the browser's platform, a `localStorage` in memory, per-test resets and the jsdom gaps the app needs.
import { flushCompileCache } from "node:module"
import { Socket } from "node:net"
import { afterAll, afterEach, beforeAll, vi } from "vitest"
// Not `@/lib/client`: loading the barrel here would bind it before a test's `vi.mock`
import { configureClient } from "@/lib/client/setup"
import { resetResources } from "@/lib/client/state/resource"
import { browserClientPlatform } from "@/lib/clientSetup"

let unmount: (() => void) | undefined
// Only with a document: loading the two libraries is slow
if (typeof document !== "undefined") {
  await import("@testing-library/jest-dom/vitest")
  // `pure`: the main entry would register its unmounting here, which then runs after the resets below
  const { cleanup, configure } = await import("@testing-library/react/pure")
  // The main entry unmounts and sets the act flag only as it loads, once per worker and not per file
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

class MemoryStorage implements Storage {
  private readonly items = new Map<string, string>()
  get length() { return this.items.size }
  key(index: number) { return [...this.items.keys()][index] ?? null }
  getItem(key: string) { return this.items.get(key) ?? null }
  setItem(key: string, value: string) { this.items.set(key, String(value)) }
  removeItem(key: string) { this.items.delete(key) }
  clear() { this.items.clear() }
}

// Node's own `localStorage` is undefined without a file to keep it in, and it hides jsdom's
const testStorage = new MemoryStorage()
Object.defineProperty(globalThis, "localStorage", { configurable: true, writable: true, value: testStorage })
// Registered first, so it runs after the unmount and the other resets; a test's stub of the global is not touched
afterEach(() => testStorage.clear())

// Set up before the test file loads: some build backend URLs while collecting
configureClient(browserClientPlatform)
// Storage again once the test file is collected: this import resolves to the test's `vi.mock` of `@/lib/storage`
beforeAll(async () => {
  const { readStorage, writeStorage, removeStorage } = await import("@/lib/storage")
  configureClient({ ...browserClientPlatform, storage: { get: readStorage, set: writeStorage, remove: removeStorage } })
})

// jsdom has no layout or frame clock: motion runs as under reduced motion, so entering and leaving elements settle at once.
// Mocked, not imported here: files without motion would load the library too
vi.mock("framer-motion", async (importOriginal) => {
  const framerMotion = await importOriginal<typeof import("framer-motion")>()
  framerMotion.MotionGlobalConfig.skipAnimations = true
  return { ...framerMotion, useReducedMotion: () => true }
})

// Open tabs persist in sessionStorage, one test's tabs must not restore into the next
afterEach(() => { if (typeof sessionStorage !== "undefined") sessionStorage.clear() })
// Shared backend values live at module level, one test's values must not leak into the next
afterEach(resetResources)
// Per-user settings are module state too; taking their reset from the mock spares other files loading the data layer.
// After `vi.resetModules` the mock still answers the first instance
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

// jsdom has no `CSS`. jest-dom's copy of `escape` adds itself as it loads, in a worker's first file only
if (typeof document !== "undefined") {
  const { default: escape } = await import("css.escape")
  globalThis.CSS ??= { escape } as typeof CSS
  CSS.supports ??= () => false
}

// The polyfills below only fill what is missing. A test's stub of one is undone after its file, not after the test.

// jsdom has no layout: nothing is observed or scrolled into view, everything counts as visible, and text ranges have no boxes.
// `Element.prototype.animate` stays missing: framer-motion takes it as the sign that the browser runs animations
if (typeof document !== "undefined") {
  globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} }
  // As for framer-motion above: only reduced motion matches
  globalThis.matchMedia ??= (query) => ({
    media: query,
    matches: query === "(prefers-reduced-motion: reduce)",
    addEventListener() {},
    removeEventListener() {},
  }) as unknown as MediaQueryList
  Element.prototype.scrollIntoView ??= () => {}
  Element.prototype.scrollTo ??= function scrollAtOnce(this: Element, position?: ScrollToOptions | number) {
    if (typeof position !== "object") return
    this.scrollTop = position.top ?? this.scrollTop
    this.scrollLeft = position.left ?? this.scrollLeft
  }
  Element.prototype.checkVisibility ??= () => true
  if (!("innerText" in HTMLElement.prototype)) {
    Object.defineProperty(HTMLElement.prototype, "innerText", {
      configurable: true,
      get(this: HTMLElement) { return this.textContent },
    })
  }
  // SAFETY: an empty array with `item` answers every read of a DOMRectList (length, index, iteration, item)
  Range.prototype.getClientRects ??= () => Object.assign([], { item: () => null }) as unknown as DOMRectList
  Range.prototype.getBoundingClientRect ??= () => new DOMRect()
}

/**
 * jsdom's `getComputedStyle`, cheap for `display`, `visibility` and `opacity` on a page without a stylesheet, because jsdom
 * matches its whole default stylesheet again after each DOM change. An inline `unset` of the last two is answered as `unset`.
 */
function withCheapVisibility(computeStyle: typeof getComputedStyle): typeof getComputedStyle {
  const displays = new Map<string, string>()

  // All that the default stylesheet's `display` rules select by, and the inline style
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

  // The default stylesheet sets neither `visibility` nor `opacity`, so only inline styles do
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
