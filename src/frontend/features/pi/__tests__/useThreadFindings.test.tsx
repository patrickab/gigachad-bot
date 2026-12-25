// The Findings view: shows the newest exploration's overview, says so when there is none, shows a failed read, and reads nothing while its panel is hidden.
import { render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { FindingsView } from "../useThreadFindings"

const client = vi.hoisted(() => ({ listExplorations: vi.fn(), loadFindingsOverview: vi.fn() }))
const panel = vi.hoisted(() => ({ isShown: true }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...client }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => true }))
vi.mock("@/features/editor/FilePanel", async (importOriginal) => ({ ...await importOriginal<typeof import("@/features/editor/FilePanel")>(), usePanelTabShown: (id: string) => id === "findings" && panel.isShown }))

beforeEach(() => {
  vi.resetAllMocks()
  panel.isShown = true
})

it("shows the overview of the last changed exploration", async () => {
  client.listExplorations.mockResolvedValue(["shop/explorations/new", "shop/explorations/old"])
  client.loadFindingsOverview.mockResolvedValue("## Open (1)\n\n| No. | Finding |\n| --- | --- |\n| 7 | Lock leaks |")
  render(<FindingsView repo="/git/shop" />)
  expect(await screen.findByRole("cell", { name: "Lock leaks" })).toBeInTheDocument()
  expect(client.loadFindingsOverview).toHaveBeenCalledWith("shop/explorations/new")
  expect(screen.getByRole("button", { name: "Exploration" })).toHaveTextContent("new")
})

it("points to /explore when the repository has no exploration", async () => {
  client.listExplorations.mockResolvedValue([])
  render(<FindingsView repo="/git/shop" />)
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
  expect(client.loadFindingsOverview).not.toHaveBeenCalled()
})

it("shows why a read failed", async () => {
  client.listExplorations.mockRejectedValue(new Error("genai-host is down"))
  render(<FindingsView repo="/git/shop" />)
  expect(await screen.findByRole("alert")).toHaveTextContent("genai-host is down")
})

it("reads nothing while hidden, and at once when shown", async () => {
  client.listExplorations.mockResolvedValue([])
  panel.isShown = false
  const { rerender } = render(<FindingsView repo="/git/shop" />)
  expect(client.listExplorations).not.toHaveBeenCalled()
  panel.isShown = true
  rerender(<FindingsView repo="/git/shop" />)
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
})
