// @vitest-environment jsdom
import { act, fireEvent, render, screen } from "@testing-library/react"
import { useEffect, type ReactNode } from "react"
import { beforeEach, expect, it, vi } from "vitest"
import { SnapContentLayer, SnapControls, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, floatOwnView, openView, openViews, returnView } from "@/components/ui/snap-view/openViews"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { useEventListener } from "@/hooks/useEventListener"
import { useStore } from "@/hooks/useStore"
import { WorkbenchFrame } from "../WorkbenchFrame"
import { useWorkbenchPlaces } from "../arrangement"
import type { FramedView } from "../WorkbenchSplit"

const ID = "workbench:t1"
const mounts = vi.fn()
/** The keys the editor takes for its own. */
const ownKeys = vi.fn()

const PanelHost = ({ children }: { children: ReactNode }) => <FilePanelProvider>{children}<FilePanelSlot /></FilePanelProvider>

function Editor() {
  useEffect(() => { mounts() }, [])
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => { if (isOwnKeyTarget(event.target)) ownKeys(event.key) })
  return <input aria-label="Neovim" />
}

function App({ view = "editor", onViewChange = () => {} }: { view?: FramedView; onViewChange?: (view: FramedView) => void }) {
  const own = useStore(openViews, (views) => views.find(({ id }) => id === ID))
  const places = useWorkbenchPlaces("/a.md")
  return <>
    <div data-testid="tab">
      <WorkbenchFrame places={places} framedView={view} onFramedViewChange={onViewChange} title="a.md" editor={() => <Editor />} renderPane={() => <p>Rendered</p>} renderChat={(place) => <p>Chat {place}</p>} status="Built" snap={{ id: ID, isFramed: own !== undefined }} />
    </div>
    {own?.dockedIn === null && <div data-testid="window"><SnapControls id={ID} /><SnapSlot id={ID} /></div>}
    <SnapContentLayer />
  </>
}

beforeEach(() => { openViews.set([]); mounts.mockClear(); ownKeys.mockClear(); vi.stubGlobal("innerWidth", 1440) })

it("keeps the editor mounted with its unsaved text through window, closing and the way back", () => {
  render(<App />, { wrapper: PanelHost })
  const editor = screen.getByLabelText<HTMLInputElement>("Neovim")
  editor.value = "unsaved"
  const isIn = (place: string) => screen.getByTestId(place).contains(editor)
  const isInPanel = () => editor.closest("aside") !== null
  expect(isInPanel()).toBe(true)

  act(() => floatOwnView("workbench", "t1", { path: "/a.md", projectSlug: null }))
  expect(isIn("window")).toBe(true)
  act(() => closeView(ID))
  expect(screen.queryByTestId("window")).toBeNull()
  expect(editor.isConnected).toBe(true)
  act(() => returnView(ID))
  expect(isInPanel()).toBe(true)

  expect(editor.value).toBe("unsaved")
  expect(mounts).toHaveBeenCalledTimes(1)
})

it("raises the document's window on a press into its editor, which takes the window's keys as its own", () => {
  render(<App />, { wrapper: PanelHost })
  act(() => {
    floatOwnView("workbench", "t1", { path: "/a.md", projectSlug: null })
    openView("other", { path: "", projectSlug: null })
  })
  expect(openViews.get().at(-1)?.id).not.toBe(ID)
  fireEvent.pointerDown(screen.getByLabelText("Neovim"))
  expect(openViews.get().at(-1)?.id).toBe(ID)
  fireEvent.keyDown(screen.getByLabelText("Neovim"), { key: "Escape" })
  expect(ownKeys).toHaveBeenCalledWith("Escape")
})

it("switches the pane in the window's bar, and shows the status in the window", () => {
  act(() => floatOwnView("workbench", "t1", { path: "/a.md", projectSlug: null }))
  const onViewChange = vi.fn()
  render(<App view="render" onViewChange={onViewChange} />)
  const frame = screen.getByTestId("window")
  expect(frame).toHaveTextContent("Built")
  act(() => screen.getByRole("button", { name: "Editor" }).click())
  expect(onViewChange).toHaveBeenCalledWith("editor")
})

it("starts on the chat with the editor open, and joins document and editor when the document takes the center", () => {
  render(<App />, { wrapper: PanelHost })
  const press = (key: string) => fireEvent.keyDown(window, { key, altKey: true })
  const tab = screen.getByTestId("tab")
  expect(screen.getByText("Chat center")).toBeInTheDocument()
  const editor = screen.getByLabelText("Neovim")
  expect(editor.closest("aside")).not.toBeNull()
  press("2")
  expect(screen.queryByText("Chat center")).toBeNull()
  expect(tab).toContainElement(screen.getByText("Rendered"))
  expect(tab).toContainElement(editor)
  fireEvent.click(screen.getByRole("button", { name: /Pull apart/ }))
  expect(screen.getByText("Chat center")).toBeInTheDocument()
  expect(editor.closest("aside")).not.toBeNull()
  expect(mounts).toHaveBeenCalledTimes(1)
})
