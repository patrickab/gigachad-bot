// The Findings view: shows the newest exploration's overview, says so when there is none, shows a failed read, and reads nothing while its panel is hidden.
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { FindingsView } from "../useThreadFindings"

const client = vi.hoisted(() => ({ listExplorations: vi.fn(), loadFindingsOverview: vi.fn() }))
const panel = vi.hoisted(() => ({ isShown: true }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...client }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => true }))
vi.mock("@/features/editor/FilePanel", async (importOriginal) => ({ ...await importOriginal<typeof import("@/features/editor/FilePanel")>(), usePanelTabShown: (id: string) => id === "findings" && panel.isShown }))

const OWN_IDS = ["harness-1", "thread-1"]

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => void stored.set(key, value), removeItem: (key: string) => void stored.delete(key),
  })
  vi.resetAllMocks()
  panel.isShown = true
})

it("shows the overview of the last changed exploration", async () => {
  client.listExplorations.mockResolvedValue(["shop/explorations/new", "shop/explorations/old"])
  client.loadFindingsOverview.mockResolvedValue("## Open (1)\n\n| No. | Finding |\n| --- | --- |\n| 7 | Lock leaks |")
  render(<FindingsView repo="/git/shop" ownIds={OWN_IDS} />)
  expect(await screen.findByRole("cell", { name: "Lock leaks" })).toBeInTheDocument()
  expect(client.loadFindingsOverview).toHaveBeenCalledWith("shop/explorations/new", OWN_IDS)
  expect(screen.getByRole("button", { name: "Exploration" })).toHaveTextContent("new")
})

it("shows the session's findings first and the repository's under Global", async () => {
  client.listExplorations.mockImplementation(async (_repo: string, sessions?: string[]) => (sessions ? [] : ["shop/explorations/old"]))
  client.loadFindingsOverview.mockResolvedValue("Lock leaks")
  render(<FindingsView repo="/git/shop" ownIds={OWN_IDS} />)
  expect(await screen.findByText(/No findings from this session/)).toBeInTheDocument()
  expect(client.listExplorations).toHaveBeenLastCalledWith("/git/shop", OWN_IDS)

  fireEvent.click(screen.getByRole("button", { name: "Global" }))
  expect(await screen.findByText("Lock leaks")).toBeInTheDocument()
  expect(client.loadFindingsOverview).toHaveBeenLastCalledWith("shop/explorations/old", undefined)
})

it("drops the other scope's findings in every view when one switches, also while the new read fails", async () => {
  client.listExplorations.mockImplementation(async (_repo: string, sessions?: string[]) => {
    if (!sessions) throw new Error("genai-host is down")
    return ["shop/explorations/own"]
  })
  client.loadFindingsOverview.mockResolvedValue("Lock leaks")
  render(<><FindingsView repo="/git/shop" ownIds={OWN_IDS} /><FindingsView repo="/git/shop" ownIds={OWN_IDS} /></>)
  expect(await screen.findAllByText("Lock leaks")).toHaveLength(2)
  fireEvent.click(screen.getAllByRole("button", { name: "Global" })[0])
  expect(await screen.findAllByRole("alert")).toHaveLength(2)
  expect(screen.queryByText("Lock leaks")).toBeNull()
})

it("points to /explore when the repository has no exploration", async () => {
  client.listExplorations.mockResolvedValue([])
  render(<FindingsView repo="/git/shop" ownIds={OWN_IDS} />)
  fireEvent.click(screen.getByRole("button", { name: "Global" }))
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
  expect(client.loadFindingsOverview).not.toHaveBeenCalled()
})

it("shows why a read failed", async () => {
  client.listExplorations.mockRejectedValue(new Error("genai-host is down"))
  render(<FindingsView repo="/git/shop" ownIds={OWN_IDS} />)
  expect(await screen.findByRole("alert")).toHaveTextContent("genai-host is down")
})

it("reads nothing while hidden, and at once when shown", async () => {
  client.listExplorations.mockResolvedValue([])
  panel.isShown = false
  const { rerender } = render(<FindingsView repo="/git/shop" ownIds={OWN_IDS} />)
  expect(client.listExplorations).not.toHaveBeenCalled()
  panel.isShown = true
  rerender(<FindingsView repo="/git/shop" ownIds={OWN_IDS} />)
  expect(await screen.findByText(/No findings from this session/)).toBeInTheDocument()
})
