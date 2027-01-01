// Tests of when a list counts as looked at.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { renderHook } from "@testing-library/react"
import { useLastLook } from "../useLastLook"

const NOW_MS = Date.parse("2026-12-31T12:00:00Z")
const DAY_MS = 24 * 60 * 60 * 1000
const LANDED_MS = NOW_MS - 60_000
const LONG_LOOK_MS = 30_000

beforeEach(() => { vi.useFakeTimers({ toFake: ["Date"], now: NOW_MS }) })
afterEach(() => { vi.useRealTimers() })

interface Look { list: string; isShown: boolean; newestLandingMs: number | null }
const look = (initialProps: Look) => renderHook(({ list, isShown, newestLandingMs }: Look) => useLastLook(list, isShown, newestLandingMs), { initialProps })
const SHOWN: Look = { list: "repo", isShown: true, newestLandingMs: LANDED_MS }
const readFor = (ms: number) => vi.setSystemTime(Date.now() + ms)
const nextLook = (list = "repo") => look({ ...SHOWN, list }).result.current

it("shows the last day as new at the first look, and keeps that while the list is read", () => {
  const { result, rerender } = look(SHOWN)
  readFor(LONG_LOOK_MS)
  rerender({ ...SHOWN, newestLandingMs: LANDED_MS + 5 })
  expect(result.current).toBe(NOW_MS - DAY_MS)
})

it.each<[string, (view: ReturnType<typeof look>) => void]>([
  ["the view closes", ({ unmount }) => unmount()],
  ["the view hides", ({ rerender }) => rerender({ ...SHOWN, isShown: false })],
  ["the page goes", () => { window.dispatchEvent(new Event("pagehide")) }],
  ["another list shows", ({ rerender }) => rerender({ ...SHOWN, list: "other", newestLandingMs: 1 })],
])("counts what the list showed as seen once %s", (_name, leave) => {
  const view = look(SHOWN)
  readFor(LONG_LOOK_MS)
  leave(view)
  expect(nextLook()).toBe(LANDED_MS)
})

it("keeps what landed after the newest shown entry new, however long the list was open", () => {
  const view = look(SHOWN)
  readFor(DAY_MS)
  view.unmount()
  expect(nextLook()).toBeLessThan(LANDED_MS + 1)
})

it.each<[string, Look, number]>([
  ["a glance", SHOWN, 200],
  ["a list not loaded yet", { ...SHOWN, newestLandingMs: null }, LONG_LOOK_MS],
])("does not count %s", (_name, props, ms) => {
  const view = look(props)
  readFor(ms)
  view.unmount()
  expect(nextLook()).toBe(Date.now() - DAY_MS)
})

it("keeps a look per list", () => {
  const view = look(SHOWN)
  readFor(LONG_LOOK_MS)
  view.unmount()
  expect(nextLook("repo#session")).toBe(Date.now() - DAY_MS)
})
