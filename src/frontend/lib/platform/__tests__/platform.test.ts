import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

type TauriTestWindow = Window & { __TAURI_INTERNALS__?: unknown }

/** The platform module as a fresh load would resolve it now. */
async function loadPlatform() {
  vi.resetModules()
  return (await import("../index")).platform
}

// One `invoke` for every load: each load installs its link handler on the same document, the first one takes the click
const invoke = vi.fn(async () => undefined)
// jsdom cannot navigate: `location.reload` is replaced, the rest of `location` is copied
const reload = vi.fn()

/** Fake the globals Tauri injects, with an `invoke` that records its calls. */
function fakeTauri() {
  invoke.mockClear()
  ;(window as TauriTestWindow).__TAURI_INTERNALS__ = { invoke }
  return invoke
}

beforeEach(() => {
  const stored = new Map<string, string>()
  reload.mockClear()
  vi.stubGlobal("location", { href: window.location.href, origin: window.location.origin, reload })
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
})

afterEach(() => {
  delete (window as TauriTestWindow).__TAURI_INTERNALS__
  vi.unstubAllGlobals()
})

describe("browser platform", () => {
  it("has no server origin and refuses to set one", async () => {
    const platform = await loadPlatform()
    expect(platform.kind).toBe("browser")
    expect(platform.serverOrigin()).toBeNull()
    expect(() => platform.setServerOrigin("https://host.example")).toThrow()
  })
})

describe("desktop platform", () => {
  it("is chosen when the Tauri globals exist", async () => {
    fakeTauri()
    expect((await loadPlatform()).kind).toBe("desktop")
  })

  it.each([
    ["host.tailnet.ts.net", "https://host.tailnet.ts.net"],
    ["https://host.tailnet.ts.net/", "https://host.tailnet.ts.net"],
    ["  https://host.tailnet.ts.net/api/ ", "https://host.tailnet.ts.net"],
    ["http://127.0.0.1:8001/api", "http://127.0.0.1:8001"],
    ["localhost:8001", "https://localhost:8001"],
  ])("stores %j as %j", async (typed, stored) => {
    fakeTauri()
    const platform = await loadPlatform()
    platform.setServerOrigin(typed)
    expect(platform.serverOrigin()).toBe(stored)
    expect(reload).toHaveBeenCalled()
  })

  it.each(["", "ftp://host.example", "https://"])("refuses %j as a server address", async (typed) => {
    fakeTauri()
    const platform = await loadPlatform()
    expect(() => platform.setServerOrigin(typed)).toThrow()
    expect(platform.serverOrigin()).toBeNull()
  })

  it("opens external URLs through the opener plugin", async () => {
    const invoke = fakeTauri()
    await (await loadPlatform()).openExternal("https://example.com/page")
    expect(invoke).toHaveBeenCalledWith("plugin:opener|open_url", { url: "https://example.com/page" })
  })

  it("opens clicked links to another origin through the opener plugin", async () => {
    const invoke = fakeTauri()
    await loadPlatform()
    const external = Object.assign(document.createElement("a"), { href: "https://example.com/doc" })
    const internal = Object.assign(document.createElement("a"), { href: "/settings" })
    document.body.append(external, internal)
    const keepPage = (event: Event) => event.preventDefault()
    document.addEventListener("click", keepPage)
    external.click()
    internal.click()
    expect(invoke.mock.calls).toEqual([["plugin:opener|open_url", { url: "https://example.com/doc" }]])
    document.removeEventListener("click", keepPage)
    external.remove()
    internal.remove()
  })
})
