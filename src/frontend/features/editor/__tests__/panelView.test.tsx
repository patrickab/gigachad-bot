// Leaving a tab of the file panel: however it goes, the panel stands as it did before the tab came to the front.
import { StrictMode, useState } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { ListChecks } from "lucide-react"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel, usePanelTabShown, usePanelView, useRevealPanelTab } from "@/features/editor/FilePanel"
import { openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { dockView, floatView, openViews } from "@/components/ui/snap-view/openViews"
import { SnapContentLayer } from "@/components/ui/snap-view/SnapContent"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { DockedViews } from "../DockedViews"
import { canvasView } from "../snapViews"

vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), onFileMove: () => () => {}, onFileRemoval: () => () => {} }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))
vi.mock("@/contexts/TabContext", async (original) => ({ ...await original<object>(), useTabId: () => "t1" }))
vi.mock("../canvas/LazyCanvas", () => ({ LazyCompanionCanvas: () => <div>drawing</div> }))
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

/** The places of the resting tabs, in their order. */
const PLACES = ["browser", "preview"] as const

/** `x` toggles a view that closes, `h` and `o` one each that is only hidden, like a running preview. The one of `h` sorts first, so it shows whenever no tab was picked. */
function Tab({ tabs, startsRunning = false }: { tabs: string[]; startsRunning?: boolean }) {
  const [isOpen, setOpen] = useState(false)
  const [isStarted, setStarted] = useState(startsRunning)
  const [isOtherStarted, setOtherStarted] = useState(startsRunning)
  const closing = usePanelView("closing", () => setOpen(true), () => setOpen(false))
  const hiding = usePanelView("hiding", () => setStarted(true))
  const other = usePanelView("other", () => setOtherStarted(true))
  usePlainKeys({ x: closing.toggle, h: hiding.toggle, o: other.toggle, n: undefined })
  const shown = { plan: usePanelTabShown("plan"), notes: usePanelTabShown("notes"), closing: closing.isShown, hiding: hiding.isShown, other: other.isShown, canvas: usePanelTabShown(`view:${openViews.get()[0]?.id}`) }
  return <>
    {tabs.map((id, index) => <PinnedPanel key={id} id={id} label={id} icon={ListChecks} place={PLACES[index]}>{id}</PinnedPanel>)}
    {isOpen && <PinnedPanel id="closing" label="closing" icon={ListChecks} place="view" onClose={closing.close}>closing body</PinnedPanel>}
    {isStarted && <PinnedPanel id="hiding" label="hiding" icon={ListChecks} place="sideQuestion">hiding body</PinnedPanel>}
    {isOtherStarted && <PinnedPanel id="other" label="other" icon={ListChecks} place="view">other body</PinnedPanel>}
    <input aria-label="field" />
    <FilePanelToggle />
    <output>{Object.entries(shown).filter(([, isShown]) => isShown).map(([id]) => id).join() || "none"}</output>
  </>
}

const page = (tabs: string[], startsRunning = false) => <FilePanelProvider><main><Tab tabs={tabs} startsRunning={startsRunning} /></main><SnapContentLayer /><DockedViews /><FilePanelSlot /></FilePanelProvider>
const open = (...tabs: string[]) => render(page(tabs))
const shownTab = () => screen.getByRole("status").textContent
const press = (key: string, init = {}, target: Element = document.body) => fireEvent.keyDown(target, { key, ...init })
const pick = (name: string) => fireEvent.click(screen.getByRole("tab", { name }))
const collapse = () => fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
const dock = () => act(() => { dockView(openSnapView(canvasView, { path: "note/ideas.canvas", projectSlug: null }), "t1") })

beforeEach(() => openViews.set([]))

it("puts back the covered tab when closed by its own button, as by the key", () => {
  open("plan", "notes")
  pick("notes")
  press("x")
  expect(shownTab()).toBe("closing")
  fireEvent.click(screen.getByRole("button", { name: "Close closing" }))
  expect(shownTab()).toBe("notes")
  press("x")
  press("x")
  expect(shownTab()).toBe("notes")
})

it("collapses the panel again that was collapsed", () => {
  open("plan")
  collapse()
  press("x")
  expect(shownTab()).toBe("closing")
  fireEvent.click(screen.getByRole("button", { name: "Close closing" }))
  expect(shownTab()).toBe("none")
})

it("leaves alone what the user opened over the view", () => {
  open("plan", "notes")
  press("x")
  pick("notes")
  fireEvent.click(screen.getByRole("button", { name: "Close closing" }))
  expect(shownTab()).toBe("notes")
})

it("hides a view that goes on and keeps its tab, also when it is alone in the panel", () => {
  open()
  press("h")
  expect(shownTab()).toBe("hiding")
  press("h")
  expect(shownTab()).toBe("none")
  expect(screen.getByText("hiding body")).toBeInTheDocument()
  press("h")
  expect(shownTab()).toBe("hiding")
})

it("goes back through two views in the order they were opened", () => {
  open("plan")
  press("h")
  press("x")
  press("x")
  expect(shownTab()).toBe("hiding")
  press("h")
  expect(shownTab()).toBe("plan")
})

it("goes back to a tab that showed without being picked", () => {
  open("plan")
  press("h")
  expect(shownTab()).toBe("hiding")
  press("h")
  expect(shownTab()).toBe("plan")
})

it("goes back to the covered tab although one sorting before it came meanwhile", () => {
  const { rerender } = open("plan")
  press("x")
  rerender(page(["notes", "plan"]))
  expect(shownTab()).toBe("closing")
  press("x")
  expect(shownTab()).toBe("plan")
})

it("shows another tab when the covered one is gone", () => {
  const { rerender } = open("plan", "notes")
  pick("notes")
  press("h")
  rerender(page(["plan"]))
  press("h")
  expect(shownTab()).toBe("plan")
})

it("goes back past a view that was closed from behind", () => {
  open("plan")
  collapse()
  press("x")
  press("h")
  fireEvent.click(screen.getByRole("button", { name: "Close closing" }))
  expect(shownTab()).toBe("hiding")
  press("h")
  expect(shownTab()).toBe("none")
})

/** Press the keys one after the other, answers what shows after each. */
const shownAfter = (keys: string) => [...keys].map((key) => {
  press(key)
  return shownTab()
})

it("shuts a panel that was empty again after two views that are only hidden", () => {
  open()
  expect(shownAfter("hoohho")).toEqual(["hiding", "other", "hiding", "none", "hiding", "other"])
})

it("shuts for good when both hidden views were there from the start", () => {
  render(page([], true))
  expect(shownTab()).toBe("hiding")
  expect(shownAfter("h")).toEqual(["none"])
})

it("goes back to the start when a covered view is brought forward again", () => {
  open("plan")
  collapse()
  expect(shownAfter("xhxxh")).toEqual(["closing", "hiding", "closing", "hiding", "none"])
  expect(shownAfter("hohho")).toEqual(["hiding", "other", "hiding", "other", "none"])
})

it("opens for a tab that appears after a view left the panel empty", () => {
  const { rerender } = open()
  expect(shownAfter("xx")).toEqual(["closing", "none"])
  rerender(page(["plan"]))
  expect(shownTab()).toBe("plan")
})

it.each([["closed", () => fireEvent.click(screen.getByRole("button", { name: "Close ideas" }))], ["floated", () => act(() => floatView(openViews.get()[0].id))]])(
  "puts back what a snapped view covered once it is %s", (_, leave) => {
    open("plan", "notes")
    pick("notes")
    collapse()
    dock()
    expect(shownTab()).toBe("canvas")
    leave()
    expect(shownTab()).toBe("none")
  })

it("opens over a snapped view, which holds the front, and gives it back", () => {
  open("plan")
  dock()
  press("x")
  expect(shownTab()).toBe("closing")
  press("x")
  expect(shownTab()).toBe("canvas")
})

it("hears no key typed into a field, with a modifier, held down or behind a dialog", () => {
  open("plan")
  press("x", {}, screen.getByRole("textbox", { name: "field" }))
  for (const init of [{ ctrlKey: true }, { altKey: true }, { metaKey: true }, { shiftKey: true }, { repeat: true }]) press("x", init)
  const dialog = document.body.appendChild(document.createElement("div"))
  dialog.setAttribute("aria-modal", "true")
  press("x")
  dialog.remove()
  expect(shownTab()).toBe("plan")
  expect(press("n")).toBe(true)
  press("x")
  expect(shownTab()).toBe("closing")
})

/** Beside the tab `plan` the views `ids`, each revealed as it comes, like a preview the user starts. */
function Revealed({ ids }: { ids: string[] }) {
  const revealTab = useRevealPanelTab()
  const shown = { plan: usePanelTabShown("plan"), notes: usePanelTabShown("notes"), first: usePanelTabShown("first"), second: usePanelTabShown("second") }
  return <>
    {["plan", "notes"].map((id, index) => <PinnedPanel key={id} id={id} label={id} icon={ListChecks} place={PLACES[index]}>{id}</PinnedPanel>)}
    {ids.map((id) => <PinnedPanel key={id} id={id} label={id} icon={ListChecks} place="result" revealKey="1">{id}</PinnedPanel>)}
    <FilePanelToggle />
    <button onClick={() => revealTab("first", "user")}>Start first</button>
    <output>{Object.entries(shown).filter(([, isShown]) => isShown).map(([id]) => id).join() || "none"}</output>
  </>
}
const revealed = (...ids: string[]) => <FilePanelProvider><main><Revealed ids={ids} /></main><FilePanelSlot /></FilePanelProvider>

it("collapses the panel again when two views over each other end at once", () => {
  const { rerender } = render(revealed())
  collapse()
  rerender(revealed("first"))
  // Before the other in the tree, so the covering view leaves first
  rerender(revealed("second", "first"))
  expect(shownTab()).toBe("second")
  rerender(revealed())
  expect(shownTab()).toBe("none")
})

it("collapses the panel again in strict mode, which mounts a view twice", () => {
  const { rerender } = render(<StrictMode>{revealed()}</StrictMode>)
  collapse()
  fireEvent.click(screen.getByRole("button", { name: "Start first" }))
  rerender(<StrictMode>{revealed("first")}</StrictMode>)
  expect(shownTab()).toBe("first")
  rerender(<StrictMode>{revealed()}</StrictMode>)
  expect(shownTab()).toBe("none")
})

it("forgets what a tab still to come covers once the user shuts and opens the panel", () => {
  const { rerender } = render(revealed())
  collapse()
  fireEvent.click(screen.getByRole("button", { name: "Start first" }))
  collapse()
  fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  rerender(revealed("first"))
  expect(shownTab()).toBe("first")
  rerender(revealed())
  expect(shownTab()).toBe("plan")
})
