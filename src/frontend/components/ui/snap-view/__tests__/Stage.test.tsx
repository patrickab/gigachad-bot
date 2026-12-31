// Tests of the stage: its view covers the chat, keeps its content until the closing card slid off, and gives the chat back at once.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { StickyNote } from "lucide-react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"

const slide = vi.hoisted(() => ({ end: null as (() => void) | null }))
vi.mock("framer-motion", async (importOriginal) => ({
  ...await importOriginal<typeof import("framer-motion")>(),
  // A way that lasts until the test ends it
  animate: (_value: unknown, _to: unknown, { onComplete }: { onComplete?: () => void }) => {
    slide.end = onComplete ?? null
    return { stop: () => { slide.end = null } }
  },
}))

import { frontTab, showStage } from "../content"
import { defineSnapView } from "../defineSnapView"
import { closeView, floatView, leavingStages, openViews } from "../openViews"
import { SnapContentLayer } from "../SnapContent"
import { Stage } from "../Stage"

const drawing = defineSnapView({ kind: "stage-test", noun: "drawing", icon: StickyNote, useTitle: () => "Drawing", render: ({ path }) => <input aria-label={path} /> })
const tab = { tab: { id: "one", workspaceItem: null }, isActive: true } as unknown as TabContextValue

const endSlide = () => act(() => slide.end?.())
const open = (path = "graph") => act(() => showStage(drawing, { path }))
const closeStage = () => act(() => closeView(openViews.get().at(-1)!.id))
const chat = () => screen.getByText("Chat").parentElement!

let unmount: () => void
beforeEach(() => {
  act(() => { openViews.set([]); frontTab.set("one") })
  ;({ unmount } = render(<TabContext.Provider value={tab}><Stage><p>Chat</p></Stage><SnapContentLayer /></TabContext.Provider>))
})
afterEach(() => { act(() => { openViews.set([]); frontTab.set(null) }); unmount() })

it("covers the chat, and closed slides away with its content while the chat is back at once", () => {
  open()
  expect(chat()).toHaveAttribute("inert")
  closeStage()
  expect(chat()).not.toHaveAttribute("inert")
  expect(screen.getByLabelText("graph")).toBeInTheDocument()
  endSlide()
  expect(screen.queryByLabelText("graph")).toBeNull()
  expect(screen.queryByLabelText("Stage")).toBeNull()
})

it("goes on with the same content when it is opened again on its way out", () => {
  open()
  fireEvent.change(screen.getByLabelText("graph"), { target: { value: "typed" } })
  closeStage()
  open()
  endSlide()
  expect(screen.getByLabelText("graph")).toHaveValue("typed")
  expect(leavingStages.get()).toEqual([])
})

it("keeps nothing of a view that makes room for another one, floats or goes with its tab", () => {
  open()
  open("other")
  expect(screen.queryByLabelText("graph")).toBeNull()
  act(() => void floatView(openViews.get()[0].id))
  expect(screen.queryByLabelText("Stage")).toBeNull()
  open()
  closeStage()
  expect(leavingStages.get()).toHaveLength(1)
  unmount()
  expect(leavingStages.get()).toEqual([])
})
