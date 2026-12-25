// The kanban board's add-card dialog: what happens to the typed text when the backend refuses the card.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { ProjectDashboard } from "@/features/projects/ProjectDashboard"

const api = vi.hoisted(() => ({
  loadProject: vi.fn(async () => ({ slug: "proj", name: "Proj", kanban: [] })),
  addProjectCard: vi.fn(async (_slug: string, title: string, description: string, state: string) => ({ id: "card-1", title, description, state })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))

it("keeps the typed card when adding it fails and closes once a retry succeeds", async () => {
  api.addProjectCard.mockRejectedValueOnce(new Error("Storage unavailable"))
  render(<UndoDeleteProvider><ProjectDashboard slug="proj" onClose={() => {}} /></UndoDeleteProvider>)

  fireEvent.click(await screen.findByRole("button", { name: "Add card to Doing" }))
  const title = await screen.findByPlaceholderText("Title")
  const description = screen.getByPlaceholderText("Description (optional)")
  fireEvent.change(title, { target: { value: "Write chapter" } })
  fireEvent.change(description, { target: { value: "The long one" } })
  fireEvent.keyDown(title, { key: "Enter" })

  expect(await screen.findByRole("alert")).toHaveTextContent("Storage unavailable")
  expect(title).toHaveValue("Write chapter")
  expect(description).toHaveValue("The long one")

  fireEvent.keyDown(title, { key: "Enter" })
  expect(await screen.findByText("Write chapter")).toBeInTheDocument()
  await waitFor(() => expect(screen.queryByPlaceholderText("Title")).not.toBeInTheDocument())
})
