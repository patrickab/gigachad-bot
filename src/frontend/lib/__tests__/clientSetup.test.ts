import { afterEach, describe, expect, it, vi } from "vitest"

type TauriTestWindow = Window & { __TAURI_INTERNALS__?: unknown; __GIGACHAD_DESKTOP__?: { mode: string; serverOrigin: string | null } }

/** `getApiBase` as a fresh load of the config and platform modules resolves it now. */
async function loadGetApiBase() {
  vi.resetModules()
  return (await import("../clientSetup")).browserClientPlatform.apiBase
}

/** A browser page at `url`: the modules read `window.location`, and find no Tauri globals. */
function openBrowserPage(url: string) {
  const { origin, hostname } = new URL(url)
  vi.stubGlobal("window", { location: { origin, hostname } })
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
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} })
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
