// Test of the Factory panel's first load (`useThreadFactory`) in the real file panel, with the factory API stubbed: the click
// that loads the panel also brings its tab to the front.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { FileText } from "lucide-react"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<object>(),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => null }))

import { FilePanelProvider, FilePanelSlot, PinnedPanel } from "@/features/editor/FilePanel"
import { AgentWindowContext } from "@/features/factory/panel/agentWindow"
import { useThreadFactory } from "../useThreadFactory"

const NO_WORK = { waveRows: [], activeAgents: [], cost: 7, brainstormRef: null }

function Thread() {
  const { aside, header } = useThreadFactory("t1", "/w/repo")
  return <>
    <output>{header.cost}</output>
    <PinnedPanel id="other" label="Other" icon={FileText} order={-1}>other panel</PinnedPanel>
    {aside}
  </>
}

beforeEach(() => vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} }))
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it("reveals the Factory panel on the click that loads the panel", async () => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "waves.list") return NO_WORK
    throw new Error("no repository")
  })
  render(
    <AgentWindowContext.Provider value={() => {}}>
      <FilePanelProvider><Thread /><FilePanelSlot /></FilePanelProvider>
    </AgentWindowContext.Provider>,
  )
  expect(await screen.findByRole("tab", { name: "Other" })).toHaveAttribute("aria-selected", "true")
  await screen.findByText("7") // The read answered: only then does the click open a brainstorm

  fireEvent.click(screen.getByRole("tab", { name: "Factory" }))
  expect(await screen.findByRole("region", { name: "Factory" }, { timeout: 5_000 })).toBeVisible()
  expect(screen.getByRole("tab", { name: "Factory" })).toHaveAttribute("aria-selected", "true")
})
