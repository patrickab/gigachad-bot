// @vitest-environment jsdom
import { act, cleanup, render, screen } from "@testing-library/react"
import { useEffect } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { SnapContentLayer, SnapControls, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, floatOwnView, openViews, returnView } from "@/components/ui/snap-view/openViews"
import { useStore } from "@/hooks/useStore"
import { WorkbenchFrame } from "../WorkbenchFrame"
import type { WorkbenchView } from "../WorkbenchSplit"

const ID = "workbench:t1"
const mounts = vi.fn()

function Editor() {
  useEffect(() => { mounts() }, [])
  return <input aria-label="Editor" />
}

function App({ view = "split", onViewChange = () => {} }: { view?: WorkbenchView; onViewChange?: (view: WorkbenchView) => void }) {
  const own = useStore(openViews, (views) => views.find(({ id }) => id === ID))
  return <>
    <div data-testid="tab">
      <WorkbenchFrame view={view} onViewChange={onViewChange} editor={<Editor />} renderPane={() => <p>Rendered</p>} chat={null} status="Built" snap={{ id: ID, isFramed: own !== undefined }} />
    </div>
    {own?.dockedIn === null && <div data-testid="window"><SnapControls id={ID} /><SnapSlot id={ID} /></div>}
    <SnapContentLayer />
  </>
}

beforeEach(() => { openViews.set([]); mounts.mockClear() })
afterEach(cleanup)

it("keeps the editor mounted with its unsaved text through window, closing and the way back", () => {
  render(<App />)
  const editor = screen.getByLabelText<HTMLInputElement>("Editor")
  editor.value = "unsaved"
  const isIn = (place: string) => screen.getByTestId(place).contains(editor)
  expect(isIn("tab")).toBe(true)

  act(() => floatOwnView("workbench", "t1", { path: "/a.md", projectSlug: null }))
  expect(isIn("window")).toBe(true)
  act(() => closeView(ID))
  expect(screen.queryByTestId("window")).toBeNull()
  expect(editor.isConnected).toBe(true)
  act(() => returnView(ID))
  expect(isIn("tab")).toBe(true)

  expect(editor.value).toBe("unsaved")
  expect(mounts).toHaveBeenCalledTimes(1)
})

it("switches the pane in the window's bar, which offers no split, and shows the status in the window", () => {
  act(() => floatOwnView("workbench", "t1", { path: "/a.md", projectSlug: null }))
  const onViewChange = vi.fn()
  render(<App view="render" onViewChange={onViewChange} />)
  const frame = screen.getByTestId("window")
  expect(frame).toHaveTextContent("Built")
  expect(screen.queryByRole("button", { name: "Split view" })).toBeNull()
  act(() => screen.getByRole("button", { name: "Editor only" }).click())
  expect(onViewChange).toHaveBeenCalledWith("editor")
})
