// The kanban board when the backend refuses: loading the project, a new card's typed text and a moved card.
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { ProjectDashboard } from "@/features/projects/ProjectDashboard"

const api = vi.hoisted(() => ({
  loadProject: vi.fn(async () => ({ slug: "proj", name: "Proj", kanban: [] })),
  addProjectCard: vi.fn(async (_slug: string, title: string, description: string, state: string) => ({ id: "card-1", title, description, state })),
  moveProjectCard: vi.fn(async (_slug: string, cardId: string, state: string) => ({ id: cardId, title: "Outline", description: "", state })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))

/** The column that the "Add card" button of `label` heads. */
const column = (label: string) => screen.getByRole("button", { name: `Add card to ${label}` }).parentElement!.parentElement!

it("shows why the project cannot be loaded and loads it on a second try", async () => {
  api.loadProject.mockRejectedValueOnce(new Error("Storage unavailable"))
  const onClose = vi.fn()
  render(<UndoDeleteProvider><ProjectDashboard slug="proj" onClose={onClose} /></UndoDeleteProvider>)

  expect(await screen.findByRole("alert")).toHaveTextContent("Storage unavailable")
  const failureWindow = screen.getByRole("dialog")
  fireEvent.click(screen.getByRole("button", { name: "Retry" }))

  expect(await screen.findByRole("button", { name: "Add card to Backlog" })).toBeInTheDocument()
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  expect(screen.getByRole("dialog")).toBe(failureWindow)
  expect(onClose).not.toHaveBeenCalled()
})

it("puts a refused move back and shows why until a move succeeds", async () => {
  api.loadProject.mockResolvedValueOnce({ slug: "proj", name: "Proj", kanban: [{ id: "card-1", title: "Outline", description: "", state: "backlog" }] } as never)
  api.moveProjectCard.mockRejectedValueOnce(new Error("Storage unavailable"))
  render(<UndoDeleteProvider><ProjectDashboard slug="proj" onClose={() => {}} /></UndoDeleteProvider>)

  fireEvent.click(await screen.findByText("Outline"))
  expect(await screen.findByRole("alert")).toHaveTextContent("Storage unavailable")
  expect(within(column("Backlog")).getByText("Outline")).toBeInTheDocument()

  fireEvent.click(screen.getByText("Outline"))
  await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument())
  expect(within(column("Doing")).getByText("Outline")).toBeInTheDocument()
})

it("keeps the reason of a refused move when a move made before it succeeds", async () => {
  const cards = ["Outline", "Draft"].map((title) => ({ id: title, title, description: "", state: "backlog" }))
  api.loadProject.mockResolvedValueOnce({ slug: "proj", name: "Proj", kanban: cards } as never)
  const earlierMove = Promise.withResolvers<(typeof cards)[number]>()
  api.moveProjectCard.mockReturnValueOnce(earlierMove.promise).mockRejectedValueOnce(new Error("Storage unavailable"))
  render(<UndoDeleteProvider><ProjectDashboard slug="proj" onClose={() => {}} /></UndoDeleteProvider>)

  fireEvent.click(await screen.findByText("Outline"))
  fireEvent.click(screen.getByText("Draft"))
  expect(await screen.findByRole("alert")).toHaveTextContent("Storage unavailable")

  await act(async () => earlierMove.resolve({ ...cards[0]!, state: "doing" }))
  expect(screen.getByRole("alert")).toHaveTextContent("Storage unavailable")
})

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
