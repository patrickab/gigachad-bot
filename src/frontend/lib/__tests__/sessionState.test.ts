// Where the state of the open window lies: lasting and apart per server in the desktop app, per browser tab in a browser.
import { afterEach, beforeEach, expect, it, vi } from "vitest"

const SERVER = "https://one.example"
const OTHER_SERVER = "https://two.example"

/** The storage module as a fresh page load resolves it, in the desktop app when `serverOrigin` is given. */
async function loadStorage(serverOrigin?: string) {
  vi.unstubAllGlobals()
  if (serverOrigin) {
    // Every command answers as the update check does without an update
    vi.stubGlobal("__TAURI_INTERNALS__", { invoke: async () => ({ kind: "none" }) })
    vi.stubGlobal("__GIGACHAD_DESKTOP__", { mode: "prod", serverOrigin })
  }
  vi.resetModules()
  return import("../storage")
}

function clearStorage() {
  localStorage.clear()
  sessionStorage.clear()
}

beforeEach(clearStorage)

afterEach(() => {
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
  vi.resetModules()
  clearStorage()
})

it("survives a new session in the desktop app", async () => {
  ;(await loadStorage(SERVER)).writeSessionState("tabs", "open")
  sessionStorage.clear()
  expect((await loadStorage(SERVER)).readSessionState("tabs")).toBe("open")
})

it("is separate per server in the desktop app", async () => {
  ;(await loadStorage(SERVER)).writeSessionState("tabs", "of one")
  const other = await loadStorage(OTHER_SERVER)
  expect(other.readSessionState("tabs")).toBeNull()
  other.writeSessionState("tabs", "of two")
  expect((await loadStorage(SERVER)).readSessionState("tabs")).toBe("of one")
})

it("lies in session storage alone in a browser", async () => {
  const storage = await loadStorage()
  storage.writeSessionState("tabs", "open")
  expect(storage.readSessionState("tabs")).toBe("open")
  expect(sessionStorage.getItem("tabs")).toBe("open")
  expect(localStorage).toHaveLength(0)
})

it("is separate per preview", async () => {
  const storage = await loadStorage()
  vi.stubEnv("NEXT_PUBLIC_PREVIEW_ID", "one")
  storage.writeSessionState("tabs", "open")
  vi.stubEnv("NEXT_PUBLIC_PREVIEW_ID", "two")
  expect(storage.readSessionState("tabs")).toBeNull()
})
