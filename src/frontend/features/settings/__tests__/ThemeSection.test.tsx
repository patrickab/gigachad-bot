// The theme section: what it shows at once, what it stores and when.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ThemeSection } from "@/features/settings/ThemeSection"
import { updateUserSettings } from "@/lib/client"
import { resetUserSettings } from "@/lib/settings/userSettings"
import { DEFAULT_THEME, PRESETS } from "@/lib/theme/customTheme"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchUserSettings: vi.fn(async () => ({})),
  updateUserSettings: vi.fn(async (changes: object) => changes),
}))

const [preset] = PRESETS
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const slide = (name: string, value: number) => fireEvent.change(screen.getByRole("slider", { name }), { target: { value: String(value) } })
const level = (name: string) => screen.getByRole<HTMLInputElement>("slider", { name }).valueAsNumber
const shownPaper = () => document.documentElement.style.getPropertyValue("--gc-dark-paper")
const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

beforeEach(() => {
  vi.useFakeTimers()
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
    key: (index: number) => [...stored.keys()][index] ?? null,
    get length() { return stored.size },
  })
  resetUserSettings()
  document.documentElement.className = ""
  document.documentElement.removeAttribute("style")
  vi.mocked(updateUserSettings).mockClear()
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("ThemeSection", () => {
  it("shows a change at once and stores only the last one after a pause", async () => {
    render(<ThemeSection />)
    slide("Hue", 100)
    slide("Hue", 200)
    expect(shownPaper()).not.toBe("")
    await pass(300)
    expect(updateUserSettings).not.toHaveBeenCalled()
    await pass(200)
    expect(updateUserSettings).toHaveBeenCalledTimes(1)
    expect(updateUserSettings).toHaveBeenCalledWith({ custom_theme: expect.objectContaining({ hue: 200 }) })
  })

  it("stores a pending change when the menu closes", async () => {
    const { unmount } = render(<ThemeSection />)
    click(preset.name)
    unmount()
    await pass(0)
    expect(updateUserSettings).toHaveBeenCalledWith({ custom_theme: preset.theme })
  })

  it("goes back to the app's own look with Default", async () => {
    render(<ThemeSection />)
    click(preset.name)
    await pass(500)
    click("Default")
    expect(shownPaper()).toBe("")
    await pass(500)
    expect(updateUserSettings).toHaveBeenLastCalledWith({ custom_theme: null })
  })

  it("keeps the highest level at or above the lowest", () => {
    render(<ThemeSection />)
    slide("Lowest", 30)
    expect(level("Highest")).toBe(30)
    slide("Highest", DEFAULT_THEME.dark.low)
    expect(level("Lowest")).toBe(DEFAULT_THEME.dark.low)
  })

  it("compares with the app's own look for as long as the button is held, also right after a change", async () => {
    render(<ThemeSection />)
    click(preset.name)
    const custom = shownPaper()
    const compare = screen.getByRole("button", { name: "Hold: before" })
    fireEvent.keyDown(compare, { key: " " })
    await pass(1000)
    expect(shownPaper()).toBe("")
    fireEvent.keyUp(compare, { key: " " })
    expect(shownPaper()).toBe(custom)
  })

  it("shows the theme again when the menu closes while the button is held", () => {
    const { unmount } = render(<ThemeSection />)
    click(preset.name)
    const custom = shownPaper()
    fireEvent.keyDown(screen.getByRole("button", { name: "Hold: before" }), { key: " " })
    unmount()
    expect(shownPaper()).toBe(custom)
  })

  it("offers the levels of the other mode through the mode button", async () => {
    render(<ThemeSection />)
    expect(level("Lowest")).toBe(DEFAULT_THEME.dark.low)
    click("Switch to light theme")
    await pass(0)
    expect(level("Lowest")).toBe(DEFAULT_THEME.light.low)
  })
})
