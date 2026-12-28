import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { zoomForKey, zoomForWheel, zoomFromStored } from "../../../../../packages/memory-store/apps/repo-map-explorer/page/zoom.ts"

type DesktopSettings = { mode: "prod" | "dev"; serverOrigin: string | null; os?: string }
type TauriTestWindow = Window & { __TAURI_INTERNALS__?: unknown; __GIGACHAD_DESKTOP__?: DesktopSettings }

/** The platform module as a fresh load would resolve it now. */
async function loadPlatform() {
  vi.resetModules()
  return (await import("../index")).platform
}

// One `invoke` for every load: each load installs its link handler on the same document, the first one takes the click
const invoke = vi.fn(async (_command: string, _args?: Record<string, unknown>) => undefined)

/** Fake the globals Tauri injects: an `invoke` that records its calls, and the stored desktop settings. */
function fakeTauri(settings: DesktopSettings = { mode: "prod", serverOrigin: null }) {
  invoke.mockClear()
  ;(window as TauriTestWindow).__TAURI_INTERNALS__ = { invoke }
  ;(window as TauriTestWindow).__GIGACHAD_DESKTOP__ = settings
  return invoke
}

const settingsCalls = () => invoke.mock.calls.filter(([command]) => command === "desktop_settings_set")

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})

afterEach(() => {
  delete (window as TauriTestWindow).__TAURI_INTERNALS__
  delete (window as TauriTestWindow).__GIGACHAD_DESKTOP__
  invoke.mockImplementation(async () => undefined)
  vi.unstubAllGlobals()
})

describe("browser platform", () => {
  it("has no server origin and refuses to set one or the mode", async () => {
    const platform = await loadPlatform()
    expect(platform.kind).toBe("browser")
    expect(platform.serverOrigin()).toBeNull()
    await expect(platform.setServerOrigin("https://host.example")).rejects.toThrow()
    expect(() => platform.mode()).toThrow()
    await expect(platform.setMode("dev")).rejects.toThrow()
  })
})

describe("desktop settings", () => {
  it("reads mode and server origin from the injected global", async () => {
    fakeTauri({ mode: "dev", serverOrigin: "https://host.example" })
    const platform = await loadPlatform()
    expect(platform.kind).toBe("desktop")
    expect(platform.mode()).toBe("dev")
    expect(platform.serverOrigin()).toBe("https://host.example")
  })

  it("switches the mode through desktop_settings_set", async () => {
    fakeTauri({ mode: "prod", serverOrigin: "https://host.example" })
    await (await loadPlatform()).setMode("dev")
    expect(settingsCalls()).toEqual([["desktop_settings_set", { mode: "dev" }]])
  })

  it.each([
    ["mode", (platform: Awaited<ReturnType<typeof loadPlatform>>) => platform.setMode("dev")],
    ["server origin", (platform: Awaited<ReturnType<typeof loadPlatform>>) => platform.setServerOrigin("https://host.example")],
  ])("passes the command's refusal of a %s to the caller", async (_setting, set) => {
    fakeTauri()
    invoke.mockImplementation(async (command: string) => {
      if (command === "desktop_settings_set") throw "no server origin stored"
      return undefined
    })
    await expect(set(await loadPlatform())).rejects.toThrow("no server origin stored")
  })

  it("migrates an old localStorage server origin once and drops the key", async () => {
    localStorage.setItem("server-origin", "https://host.example/")
    fakeTauri()
    await loadPlatform()
    expect(settingsCalls()).toEqual([["desktop_settings_set", { serverOrigin: "https://host.example" }]])
    expect(localStorage.getItem("server-origin")).toBeNull()
    await loadPlatform()
    expect(settingsCalls()).toHaveLength(1)
  })

  it("leaves the old key unread when the global has a server origin", async () => {
    localStorage.setItem("server-origin", "https://old.example")
    fakeTauri({ mode: "prod", serverOrigin: "https://host.example" })
    await loadPlatform()
    expect(settingsCalls()).toEqual([])
  })
})

describe("desktop platform", () => {
  it.each([
    ["host.tailnet.ts.net", "https://host.tailnet.ts.net"],
    ["https://host.tailnet.ts.net/", "https://host.tailnet.ts.net"],
    ["  https://host.tailnet.ts.net/api/ ", "https://host.tailnet.ts.net"],
    ["http://127.0.0.1:8001/api", "http://127.0.0.1:8001"],
    ["localhost:8001", "https://localhost:8001"],
  ])("stores %j as %j", async (typed, stored) => {
    fakeTauri()
    await (await loadPlatform()).setServerOrigin(typed)
    expect(settingsCalls()).toEqual([["desktop_settings_set", { serverOrigin: stored }]])
  })

  it.each(["", "ftp://host.example", "https://"])("refuses %j as a server address", async (typed) => {
    fakeTauri()
    await expect((await loadPlatform()).setServerOrigin(typed)).rejects.toThrow()
    expect(settingsCalls()).toEqual([])
  })

  it.each([
    ["https:", "http://host.example:8001", false],
    ["https:", "http://127.0.0.1:8001", true],
    ["https:", "http://localhost:8001", true],
    ["https:", "https://host.example", true],
    ["tauri:", "http://host.example:8001", true],
  ])("on a %s page, whether it takes %s: %s", async (protocol, address, isTaken) => {
    const page = new Proxy(window, {
      get: (target, key) => {
        const value = key === "location" ? { protocol } : Reflect.get(target, key)
        return typeof value === "function" ? value.bind(target) : value
      },
    })
    const { createDesktopPlatform } = await import("../desktop")
    const internals = { invoke: fakeTauri({ mode: "prod", serverOrigin: null, os: "android" }) }
    const stored = createDesktopPlatform(page, internals).setServerOrigin(address)
    await (isTaken ? expect(stored).resolves.toBeUndefined() : expect(stored).rejects.toThrow("only over https"))
    expect(settingsCalls()).toHaveLength(isTaken ? 1 : 0)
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
    const openerCalls = invoke.mock.calls.filter(([command]) => command === "plugin:opener|open_url")
    expect(openerCalls).toEqual([["plugin:opener|open_url", { url: "https://example.com/doc" }]])
    document.removeEventListener("click", keepPage)
    external.remove()
    internal.remove()
  })

  it("leaves the zoom alone on Android, whose webview has no command for it", async () => {
    const invoke = fakeTauri({ mode: "prod", serverOrigin: null, os: "android" })
    await loadPlatform()
    expect(invoke).not.toHaveBeenCalled()
  })

  it("applies the default zoom, and Ctrl+= / Ctrl+- / Ctrl+0 change and store it", async () => {
    const invoke = fakeTauri()
    await loadPlatform()
    const zooms = () => invoke.mock.calls.filter(([command]) => command === "plugin:webview|set_webview_zoom").map(([, args]) => args?.value as number)
    expect(zooms()).toEqual([1.25])
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "=", ctrlKey: true }))
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "-", ctrlKey: true }))
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "-", ctrlKey: true }))
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "=" }))
    expect(zooms()).toEqual([1.25, 1.35, 1.25, 1.15])
    expect(localStorage.getItem("page-zoom")).toBe("1.15")
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "0", ctrlKey: true }))
    expect(zooms().at(-1)).toBe(1.25)
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Dead", code: "Equal", ctrlKey: true }))
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Unidentified", code: "NumpadSubtract", ctrlKey: true }))
    expect(zooms().slice(-2)).toEqual([1.35, 1.25])
    window.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, ctrlKey: true }))
    window.dispatchEvent(new WheelEvent("wheel", { deltaY: -100 }))
    expect(zooms().at(-1)).toBe(1.35)
  })
})

describe("the map explorer app's copy of the zoom", () => {
  /** The zoom the desktop app shows when it starts with `stored`, and after `event` when one is given. */
  async function desktopZoom(stored: string | null, event?: Event): Promise<number> {
    fakeTauri()
    localStorage.removeItem("page-zoom")
    if (stored !== null) localStorage.setItem("page-zoom", stored)
    await loadPlatform()
    if (event) window.dispatchEvent(event)
    return invoke.mock.calls.filter(([command]) => command === "plugin:webview|set_webview_zoom").at(-1)?.[1]?.value as number
  }

  const ZOOM_LEVELS = [0.5, 0.55, 1, 1.13, 1.25, 2.95, 3]

  it.each([null, "", "big", "0", "-1", "0.49", "0.5", "1.13", " 2 ", "3", "3.01", "Infinity"])("starts at the same zoom when %j is stored", async (stored) => {
    expect(zoomFromStored(stored)).toBe(await desktopZoom(stored))
  })

  it.each<KeyboardEventInit>([
    ...["=", "+", "-", "_", "0", "a"].map((key) => ({ key, ctrlKey: true })),
    ...["Equal", "NumpadAdd", "Minus", "NumpadSubtract", "Digit0", "Numpad0", "KeyA"].map((code) => ({ key: "Unidentified", code, ctrlKey: true })),
    { key: "=", metaKey: true },
    { key: "=", ctrlKey: true, altKey: true },
    { key: "=", ctrlKey: true, shiftKey: true },
    { key: "=" },
  ])("answers the key press %j alike", async (key) => {
    const event = new KeyboardEvent("keydown", key)
    for (const level of ZOOM_LEVELS) {
      expect(zoomForKey(event, level) ?? level, `from ${level}`).toBe(await desktopZoom(String(level), event))
    }
  })

  it.each<WheelEventInit>([
    { deltaY: -100, ctrlKey: true },
    { deltaY: 100, ctrlKey: true },
    { deltaY: -1, ctrlKey: true },
    { deltaY: 0, deltaX: 50, ctrlKey: true },
    { deltaY: -100, metaKey: true },
    { deltaY: -100 },
  ])("answers the wheel step %j alike", async (step) => {
    const event = new WheelEvent("wheel", step)
    for (const level of ZOOM_LEVELS) {
      expect(zoomForWheel(event, level) ?? level, `from ${level}`).toBe(await desktopZoom(String(level), event))
    }
  })
})

describe("desktop update on load", () => {
  const ORIGIN = "https://host.example"
  const updatingIndicator = () => document.getElementById("desktop-updating")
  const updateCalls = () => invoke.mock.calls.filter(([command]) => command.startsWith("desktop_update_"))

  /** Answer the update commands with `check` and `install`, everything else with nothing. */
  function fakeUpdater(serverOrigin: string | null, check: () => Promise<unknown>, install: () => Promise<unknown> = () => new Promise(() => {})) {
    fakeTauri({ mode: "prod", serverOrigin })
    invoke.mockImplementation(async (command: string) => {
      if (command === "desktop_update_check") return check() as Promise<undefined>
      if (command === "desktop_update_install") return install() as Promise<undefined>
      return undefined
    })
  }

  /** Let pending promise callbacks run. */
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

  afterEach(() => {
    invoke.mockImplementation(async () => undefined)
    updatingIndicator()?.remove()
  })

  it("does not check without a stored origin", async () => {
    fakeUpdater(null, async () => ({ kind: "available", version: "2.0.0" }))
    await loadPlatform()
    await settle()
    expect(updateCalls()).toEqual([])
  })

  it("installs nothing when no update is available", async () => {
    fakeUpdater(ORIGIN, async () => ({ kind: "none" }))
    await loadPlatform()
    await settle()
    expect(updateCalls()).toEqual([["desktop_update_check"]])
    expect(updatingIndicator()).toBeNull()
  })

  it("shows the Updating state and installs an available update, checking once", async () => {
    fakeUpdater(ORIGIN, async () => ({ kind: "available", version: "2.0.0" }))
    await loadPlatform()
    await settle()
    expect(updateCalls()).toEqual([
      ["desktop_update_check"],
      ["desktop_update_install"],
    ])
    expect(updatingIndicator()?.textContent).toBe("Updating…")
  })

  it.each([
    ["check", () => Promise.reject("offline"), () => Promise.resolve()],
    ["install", () => Promise.resolve({ kind: "available", version: "2.0.0" }), () => Promise.reject("bad signature")],
  ])("warns and removes the Updating state when the %s fails", async (_step, check, install) => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {})
    fakeUpdater(ORIGIN, check, install)
    await loadPlatform()
    await settle()
    expect(warn).toHaveBeenCalled()
    expect(updatingIndicator()).toBeNull()
    warn.mockRestore()
  })
})
