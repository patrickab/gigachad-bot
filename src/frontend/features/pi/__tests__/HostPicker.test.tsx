// The composer's host dropdown: which hosts it lists, and what goes along to the one picked.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { appendComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { handoffUrl, takeHostHandoff } from "@/lib/hostHandoff"

const fetchHosts = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client/api/system", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api/system")>(), fetchHosts }))
vi.mock("@/contexts/SettingsContext", () => ({ useHostAccess: () => true }))

import { HostPicker } from "../HostPicker"

const HERE = { name: "desk", address: "desk.ts.net", is_current: true, origin: null }
const LAB = { name: "desk", address: "desk-1.ts.net", is_current: false, origin: "https://desk-1.ts.net" }
const assign = vi.fn()

beforeEach(() => vi.stubGlobal("location", { ...window.location, assign }))
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks() })

it("tells hosts of one name apart and opens the picked one with the project and the draft", async () => {
  fetchHosts.mockResolvedValue([HERE, LAB])
  appendComposerDraft("pi:new:/w/repo", "fix a & b")
  render(<HostPicker repo="/w/repo" draftKey="pi:new:/w/repo" />)
  fireEvent.click(await screen.findByRole("button", { name: "Host: desk" }))
  expect(screen.getByText("(current)")).toBeTruthy()
  fireEvent.click(screen.getByText("desk-1.ts.net"))
  expect(assign).toHaveBeenCalledWith(handoffUrl("https://desk-1.ts.net", { repo: "repo", text: "fix a & b" }))
})

it("does not open a host whose gigachad does not answer", async () => {
  fetchHosts.mockResolvedValue([HERE, { ...LAB, origin: null }])
  render(<HostPicker repo={null} draftKey="tab:1" />)
  fireEvent.click(await screen.findByRole("button", { name: "Host: desk" }))
  fireEvent.click(screen.getByText("Not reachable"))
  expect(assign).not.toHaveBeenCalled()
})

it("takes a hand-over out of the address once", () => {
  vi.unstubAllGlobals()
  window.history.replaceState(null, "", handoffUrl("", { repo: "my repo", text: "a+b\n#c" }))
  expect(takeHostHandoff()).toEqual({ repo: "my repo", text: "a+b\n#c" })
  expect(window.location.hash).toBe("")
  expect(takeHostHandoff()).toBeNull()
})
