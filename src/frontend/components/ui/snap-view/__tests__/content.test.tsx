/** What an overview opens shows beside the tab in front, one after the other in the same place, and stays where the user took it. */
import { act, renderHook } from "@testing-library/react"
import { beforeEach, expect, it } from "vitest"
import { frontTab, showContent, useFrontContent, useReportCovered, useShownContent } from "../content"
import { defineSnapView } from "../defineSnapView"
import { dockView, floatView, openViews } from "../openViews"

const kind = defineSnapView({ kind: "test-content", noun: "page", icon: () => null, useTitle: () => "Page", render: () => null } as never)
const places = () => openViews.get().map(({ path, dockedIn }) => [path, dockedIn])

beforeEach(() => {
  openViews.set([])
  frontTab.set("tab-1")
})

it("replaces what the overview opened before, but nothing the user took out", () => {
  const first = showContent(kind, { path: "a", title: "A" })
  expect(showContent(kind, { path: "b" })).toBe(first)
  expect(openViews.get()).toMatchObject([{ path: "b", dockedIn: "tab-1", title: undefined, shown: 2 }])

  floatView(first)
  dockView(first, "tab-1")
  showContent(kind, { path: "c" })
  expect(places()).toEqual([["b", "tab-1"], ["c", "tab-1"]])
})

it("brings what is open already to the tab in front, and leaves a window one", () => {
  const id = showContent(kind, { path: "a" })
  frontTab.set("tab-2")
  expect(showContent(kind, { path: "a" })).toBe(id)
  expect(places()).toEqual([["a", "tab-2"]])
  floatView(id)
  showContent(kind, { path: "a" })
  expect(places()).toEqual([["a", null]])
})

it("names what is on screen, not what another tab shows", () => {
  const { result } = renderHook(() => useShownContent(kind))
  act(() => void showContent(kind, { path: "a" }))
  expect(result.current).toBe("a")
  act(() => frontTab.set("tab-2"))
  expect(result.current).toBeNull()
})

it("names of several kinds the page that is in front", () => {
  const other = { ...kind, kind: "test-other" }
  const { result } = renderHook(() => useFrontContent(["test-content", "test-other"]))
  expect(result.current).toBeNull()
  const first = showContent(kind, { path: "a" })
  let second = ""
  act(() => { second = showContent(other, { path: "b" }) })
  expect(result.current?.path).toBe("b")
  act(() => void showContent(kind, { path: "a" }))
  expect(result.current?.path).toBe("a")
  // The user picks the other one's tab in the side panel
  const covered = renderHook(() => useReportCovered(first, true))
  expect(result.current?.id).toBe(second)
  covered.unmount()
  expect(result.current?.id).toBe(first)
})
