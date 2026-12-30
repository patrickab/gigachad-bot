// Which layer one Escape closes, and whose Escape it leaves alone.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { Blocks } from "lucide-react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { leftCover } from "@/components/ui/center"
import { frontTab, showContent, showStage, stepOutOfTab } from "../content"
import { defineSnapView } from "../defineSnapView"
import { ModeKeys } from "../ModeKeys"
import { openViews } from "../openViews"
import { toggleMode } from "../sidebarTools"

const view = (kind: string, isTool = false) => defineSnapView({
  kind, noun: kind, icon: Blocks, useTitle: () => kind, showsFile: false,
  ...(isTool && { sidebarTool: { order: 1, scope: "app" as const, windowSize: { width: 700, height: 500 } } }),
})
const mode = view("mode", true)
const page = view("page")

const uncover = vi.fn(() => leftCover.set(null))
const stepOut = vi.fn(() => stepOutOfTab.set(null))
const LAYERS = {
  "covered center": { open: () => leftCover.set({ isCovering: true, setCovering: uncover }), isOpen: () => leftCover.get() !== null },
  stage: { open: () => showStage(page, { path: "graph" }), isOpen: () => openViews.get().some(({ isStage }) => isStage) },
  mode: { open: () => toggleMode(mode), isOpen: () => openViews.get().some(({ kind }) => kind === "mode") },
  "tab item": { open: () => stepOutOfTab.set(stepOut), isOpen: () => stepOutOfTab.get() !== null },
}
type Layer = keyof typeof LAYERS
const openLayers = () => (Object.keys(LAYERS) as Layer[]).filter((layer) => LAYERS[layer].isOpen())

beforeEach(() => {
  act(() => { openViews.set([]); frontTab.set("t1") })
  render(<>
    <ModeKeys isEnabled repoInFront={() => null} />
    <div data-key-scope="window"><input aria-label="In a window" /></div>
    <div data-owns-keys><input aria-label="Neovim" /></div>
    <input aria-label="Taken" onKeyDown={(event) => event.preventDefault()} />
  </>)
})
afterEach(() => { act(() => { leftCover.set(null); stepOutOfTab.set(null); openViews.set([]); frontTab.set(null) }) })

it("closes one layer with each Escape, the topmost first", () => {
  act(() => { LAYERS.mode.open(); LAYERS.stage.open(); LAYERS["covered center"].open(); LAYERS["tab item"].open() })
  expect(openLayers()).toEqual(["covered center", "stage", "mode", "tab item"])
  const afterEachEscape = openLayers().map(() => {
    fireEvent.keyDown(document.body, { key: "Escape" })
    return openLayers()
  })
  expect(afterEachEscape).toEqual([["stage", "mode", "tab item"], ["mode", "tab item"], ["tab item"], []])
})

it("closes the pages over a mode's companion before the mode itself", () => {
  const companion = view("companion")
  const accompanied = defineSnapView({
    ...view("accompanied"),
    sidebarTool: { order: 2, scope: "app", windowSize: { width: 700, height: 500 }, companion: () => companion },
  })
  act(() => { toggleMode(accompanied); showContent(page, { path: "plan" }) })
  const openKinds = () => openViews.get().map(({ kind }) => kind).sort()
  expect(openKinds()).toEqual(["accompanied", "companion", "page"])
  fireEvent.keyDown(document.body, { key: "Escape" })
  expect(openKinds()).toEqual(["accompanied", "companion"])
  fireEvent.keyDown(document.body, { key: "Escape" })
  expect(openKinds()).toEqual([])
})

it.each(["In a window", "Neovim", "Taken"])("leaves an Escape alone that belongs elsewhere: %s", (name) => {
  act(() => LAYERS["tab item"].open())
  fireEvent.keyDown(screen.getByLabelText(name), { key: "Escape" })
  expect(openLayers()).toEqual(["tab item"])
})
