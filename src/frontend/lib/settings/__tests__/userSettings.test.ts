import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fetchUserSettings, updateUserSettings } from "@/lib/client"
import { startupThemeScript } from "@/lib/theme/startupTheme"
import { loadUserSettings, setUserSetting, useUserSetting, useUserSettingsReady } from "../userSettings"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchUserSettings: vi.fn(async () => ({})),
  updateUserSettings: vi.fn(async (changes: object) => changes),
}))

const cache = () => JSON.parse(localStorage.getItem("user-settings") ?? "null")

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
    key: (index: number) => [...stored.keys()][index] ?? null,
    get length() { return stored.size },
  })
  document.documentElement.className = ""
  vi.mocked(fetchUserSettings).mockReset().mockResolvedValue({})
  vi.mocked(updateUserSettings).mockReset().mockImplementation(async (changes) => changes)
})

afterEach(() => { vi.unstubAllGlobals() })

describe("user settings", () => {
  it("gives the default until set, then the value, stored on the server and in the cache", async () => {
    const { result } = renderHook(() => useUserSetting("diff_layout"))
    expect(result.current[0]).toBe("auto")
    act(() => result.current[1]("split"))
    expect(result.current[0]).toBe("split")
    expect(cache()).toEqual({ diff_layout: "split" })
    await waitFor(() => expect(updateUserSettings).toHaveBeenCalledWith({ diff_layout: "split" }))
  })

  it("takes the server's values on load and applies theme and glass to the document", async () => {
    vi.mocked(fetchUserSettings).mockResolvedValue({ theme: "light", glass: true })
    const { result } = renderHook(() => useUserSettingsReady())
    expect(result.current).toBe(false)
    await act(() => loadUserSettings())
    expect(result.current).toBe(true)
    expect(document.documentElement.classList.contains("light")).toBe(true)
    expect(document.documentElement.classList.contains("glass")).toBe(true)
    expect(cache()).toEqual({ theme: "light", glass: true })
  })

  it("shows a custom theme, keeps it for the next start and removes both with the default", async () => {
    const custom = { hue: 45, chroma: 55, tint: 35, dark: { low: 10, high: 23 }, light: { low: 95, high: 99.5 } }
    const root = document.documentElement
    vi.mocked(fetchUserSettings).mockResolvedValue({ custom_theme: custom })
    await act(() => loadUserSettings())
    expect(root.style.getPropertyValue("--gc-dark-paper")).not.toBe("")
    expect(JSON.parse(localStorage.getItem("custom-theme-variables") ?? "null").variables).toHaveProperty("--gc-light-paper")
    setUserSetting("custom_theme", null)
    expect(root.style.getPropertyValue("--gc-dark-paper")).toBe("")
    expect(localStorage.getItem("custom-theme-variables")).toBeNull()
  })

  it.each([
    { case: "a light custom theme with glass", settings: { theme: "light", glass: true, custom_theme: { hue: 45, chroma: 55, tint: 35, dark: { low: 10, high: 23 }, light: { low: 95, high: 99.5 } } } },
    { case: "the default look", settings: {} },
  ] as const)("the page's startup script shows what the app showed last: $case", async ({ settings }) => {
    vi.mocked(fetchUserSettings).mockResolvedValue(settings)
    await act(() => loadUserSettings())
    const root = document.documentElement
    const look = () => ({ classes: [...root.classList].sort(), variables: root.style.cssText, hasAccent: root.hasAttribute("data-accent"), isCustom: root.hasAttribute("data-custom-theme") })
    const shown = look()
    root.className = ""
    for (const name of ["style", "data-accent", "data-custom-theme"]) root.removeAttribute(name)
    new Function(startupThemeScript())()
    expect(look()).toEqual(shown)
  })

  it("keeps a change made while the load is in flight", async () => {
    let answer: (value: object) => void = () => {}
    vi.mocked(fetchUserSettings).mockReturnValue(new Promise((resolve) => { answer = resolve }))
    const loaded = loadUserSettings()
    setUserSetting("plan_tree_view", "timeline")
    answer({ plan_tree_view: "figures", neovim: true })
    await loaded
    expect(cache()).toEqual({ plan_tree_view: "timeline", neovim: true })
  })

  it("shows the server's value again after a failed save", async () => {
    vi.mocked(fetchUserSettings).mockResolvedValue({ diff_layout: "unified" })
    await loadUserSettings()
    const { result } = renderHook(() => useUserSetting("diff_layout"))
    vi.mocked(updateUserSettings).mockRejectedValueOnce(new Error("offline"))
    act(() => result.current[1]("split"))
    expect(result.current[0]).toBe("split")
    await waitFor(() => expect(result.current[0]).toBe("unified"))
    expect(cache()).toEqual({ diff_layout: "unified" })
  })

  it("drops a change whose save failed while the load is in flight", async () => {
    let answer: (value: object) => void = () => {}
    vi.mocked(fetchUserSettings).mockReturnValue(new Promise((resolve) => { answer = resolve }))
    vi.mocked(updateUserSettings).mockRejectedValueOnce(new Error("offline"))
    const loaded = loadUserSettings()
    await act(async () => setUserSetting("plan_tree_view", "timeline"))
    expect(updateUserSettings).toHaveBeenCalledOnce()
    answer({ plan_tree_view: "figures" })
    await loaded
    expect(cache()).toEqual({ plan_tree_view: "figures" })
  })

  it("shows another tab's values and theme without writing the cache back", () => {
    const { result } = renderHook(() => useUserSetting("theme"))
    const otherTabsCache = JSON.stringify({ theme: "light" })
    const write = vi.spyOn(localStorage, "setItem")
    act(() => { window.dispatchEvent(new StorageEvent("storage", { key: "user-settings", newValue: otherTabsCache })) })
    expect(result.current[0]).toBe("light")
    expect(document.documentElement.classList.contains("light")).toBe(true)
    expect(write).not.toHaveBeenCalled()
  })

  it("reads another device's picks when the page becomes visible, so adding picks keeps them", async () => {
    await loadUserSettings()
    const { result } = renderHook(() => useUserSetting("harness_models"))
    vi.mocked(fetchUserSettings).mockResolvedValue({ harness_models: { codex: ["gpt"] } })
    act(() => { document.dispatchEvent(new Event("visibilitychange")) })
    await waitFor(() => expect(result.current[0]).toEqual({ codex: ["gpt"] }))
    act(() => result.current[1]({ ...result.current[0], claudeAgent: ["opus"] }))
    await waitFor(() => expect(updateUserSettings).toHaveBeenCalledWith({ harness_models: { codex: ["gpt"], claudeAgent: ["opus"] } }))
  })

  it("keeps a change still being stored over a load that starts meanwhile", async () => {
    let answerStore: (value: object) => void = () => {}
    vi.mocked(updateUserSettings).mockReturnValue(new Promise((resolve) => { answerStore = resolve }))
    await act(async () => setUserSetting("diff_layout", "split"))
    vi.mocked(fetchUserSettings).mockResolvedValue({ diff_layout: "unified" })
    await loadUserSettings()
    expect(cache()).toEqual({ diff_layout: "split" })
    await act(async () => answerStore({ diff_layout: "split" }))
    await loadUserSettings()
    expect(cache()).toEqual({ diff_layout: "unified" })
  })

  it("uploads settings this browser kept before they moved to the server, once, and drops their keys", async () => {
    localStorage.setItem("theme", "light")
    localStorage.setItem("harness-models:claudeAgent", JSON.stringify(["claude-opus-5-5"]))
    localStorage.setItem("diff-layout", "split")
    vi.mocked(fetchUserSettings).mockResolvedValue({ diff_layout: "unified" })
    vi.mocked(updateUserSettings).mockImplementation(async (changes) => ({ diff_layout: "unified", ...changes }))
    await loadUserSettings()
    expect(updateUserSettings).toHaveBeenCalledWith({ theme: "light", harness_models: { claudeAgent: ["claude-opus-5-5"] } })
    expect(cache()).toEqual({ diff_layout: "unified", theme: "light", harness_models: { claudeAgent: ["claude-opus-5-5"] } })
    expect(localStorage.getItem("theme")).toBeNull()
    expect(localStorage.getItem("harness-models:claudeAgent")).toBeNull()
  })
})
