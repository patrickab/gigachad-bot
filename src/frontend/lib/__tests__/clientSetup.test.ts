// Which backend address the browser and the desktop app resolve, and where the page's theme stylesheet comes from.
import { afterEach, describe, expect, it, vi } from "vitest"

type TauriTestWindow = Window & { __TAURI_INTERNALS__?: unknown; __GIGACHAD_DESKTOP__?: { mode: string; serverOrigin: string | null } }

/** `getApiBase` as a fresh load of the config and platform modules resolves it now. */
async function loadGetApiBase() {
  vi.resetModules()
  return (await import("../clientSetup")).browserClientPlatform.apiBase
}

/** The theme stylesheet link that the page's inline script adds to the head, undefined when it adds none. */
async function addedStylesheet(page: object): Promise<HTMLLinkElement | undefined> {
  const { themeStylesheetScript } = await import("../clientSetup")
  const added: HTMLLinkElement[] = []
  const pageDocument = { createElement: (name: string) => document.createElement(name), head: { append: (link: HTMLLinkElement) => { added.push(link) } } }
  new Function("window", "location", "document", themeStylesheetScript())(page, (page as Window).location, pageDocument)
  return added[0]
}

/** A browser page at `url`: the modules read `window.location`, and find no Tauri globals. */
function openBrowserPage(url: string) {
  stubPage(url, {})
}

/** A page at `url` whose `window` holds `globals`, as far as the modules read it. */
function stubPage(url: string, globals: object) {
  const { origin, hostname } = new URL(url)
  const page = { location: { origin, hostname }, document, open: () => null, ...globals }
  vi.stubGlobal("window", page)
  return page
}

afterEach(() => {
  // eslint-disable-next-line no-restricted-properties -- the test fakes the globals Tauri injects
  delete (window as TauriTestWindow).__TAURI_INTERNALS__
  delete (window as TauriTestWindow).__GIGACHAD_DESKTOP__
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

describe("getApiBase in the desktop app", () => {
  it("answers the injected server origin plus /api, and refuses before one is chosen", async () => {
    const desktopWindow = window as TauriTestWindow
    // eslint-disable-next-line no-restricted-properties -- the test fakes the globals Tauri injects
    desktopWindow.__TAURI_INTERNALS__ = { invoke: vi.fn(async () => undefined) }
    desktopWindow.__GIGACHAD_DESKTOP__ = { mode: "prod", serverOrigin: null }
    const getApiBase = await loadGetApiBase()

    expect(() => getApiBase()).toThrow()
    desktopWindow.__GIGACHAD_DESKTOP__ = { mode: "prod", serverOrigin: "https://host.tailnet.ts.net" }
    expect(getApiBase()).toBe("https://host.tailnet.ts.net/api")
  })
})

describe("normalizeServerOrigin", () => {
  it.each([
    ["`https://host.tailnet.ts.net`", "https://host.tailnet.ts.net"],
    [" \"host.tailnet.ts.net/api\" ", "https://host.tailnet.ts.net"],
    ["<http://127.0.0.1:8001/>", "http://127.0.0.1:8001"],
  ])("strips what a pasted address carries around it: %s", async (input, origin) => {
    const { normalizeServerOrigin } = await import("@/lib/platform/desktop")
    expect(normalizeServerOrigin(input)).toBe(origin)
  })

  it("refuses a host no server can have", async () => {
    const { normalizeServerOrigin } = await import("@/lib/platform/desktop")
    expect(() => normalizeServerOrigin("https://ho`st.ts.net")).toThrow(/Not a server address/)
  })
})

describe("getApiBase in the browser", () => {
  it.each([
    { case: "configured path, resolved against the page", page: "https://dev.tailnet.ts.net/", configured: "/preview-api/8100/api", expected: "https://dev.tailnet.ts.net/preview-api/8100/api" },
    { case: "configured absolute URL", page: "https://app.example.com/", configured: "https://api.example.com/api", expected: "https://api.example.com/api" },
    { case: "the page's /api on a non-loopback host", page: "https://dev.tailnet.ts.net/", configured: "", expected: "https://dev.tailnet.ts.net/api" },
    { case: "the local backend on localhost", page: "http://localhost:2999/", configured: "", expected: "http://127.0.0.1:9001/api" },
    { case: "the local backend on 127.0.0.1", page: "http://127.0.0.1:2999/", configured: "", expected: "http://127.0.0.1:9001/api" },
  ])("$case", async ({ page, configured, expected }) => {
    vi.stubEnv("NEXT_PUBLIC_API_BASE", configured)
    vi.stubEnv("LOCAL_BACKEND_API_BASE", "http://127.0.0.1:9001/api")
    openBrowserPage(page)
    const getApiBase = await loadGetApiBase()
    expect(getApiBase()).toBe(expected)
  })
})

describe("the page's theme stylesheet", () => {
  const TAILNET_PAGE = "https://dev.tailnet.ts.net/"
  const desktop = (serverOrigin: string | null) => ({ __TAURI_INTERNALS__: { invoke: async () => undefined }, __GIGACHAD_DESKTOP__: { mode: "prod", serverOrigin, os: "android" } })

  it.each([
    { case: "a configured base", url: TAILNET_PAGE, configured: "https://api.example.com/api", globals: {} },
    { case: "a path as base", url: TAILNET_PAGE, configured: "/preview-api/8100/api", globals: {} },
    { case: "a loopback page", url: "http://localhost:2999/", configured: "", globals: {} },
    { case: "a page on another host", url: TAILNET_PAGE, configured: "", globals: {} },
    { case: "the desktop app with a server", url: "http://tauri.localhost/", configured: "", globals: desktop("https://host.tailnet.ts.net") },
  ])("comes from the data layer's backend: $case", async ({ url, configured, globals }) => {
    vi.stubEnv("NEXT_PUBLIC_API_BASE", configured)
    const page = stubPage(url, globals)
    const getApiBase = await loadGetApiBase()
    expect((await addedStylesheet(page))?.getAttribute("href")).toBe(`${getApiBase()}/theme.css`)
  })

  it("applies only once it has loaded, so that a silent server holds back nothing", async () => {
    const link = (await addedStylesheet(stubPage(TAILNET_PAGE, {})))!
    expect(link.media).toBe("print")
    link.dispatchEvent(new Event("load"))
    expect(link.media).toBe("all")
  })

  it("is left out in the desktop app without a server, where the data layer refuses", async () => {
    const page = stubPage("http://tauri.localhost/", desktop(null))
    const getApiBase = await loadGetApiBase()
    expect(await addedStylesheet(page)).toBeUndefined()
    expect(() => getApiBase()).toThrow()
  })
})
