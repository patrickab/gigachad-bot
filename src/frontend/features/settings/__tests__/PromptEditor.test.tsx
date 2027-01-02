// The prompt editor: saved prompts reach every tab, and each refused read or change shows its reason without losing text.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { PromptEditor } from "@/features/settings/PromptEditor"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { promptsResource } from "@/lib/client"

const api = vi.hoisted(() => ({
  fetchPromptList: vi.fn(async () => [{ slug: "coder", name: "Coder", includes: [] }]),
  fetchPromptBlocks: vi.fn(async () => ({})),
  fetchPromptRaw: vi.fn(async () => ({ content: "old" })),
  savePrompt: vi.fn(async () => {}),
  savePromptOrder: vi.fn(async () => {}),
  createPrompt: vi.fn(async () => {}),
  fetchPrompts: vi.fn(async () => ({ coder: "new" })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))

const renderEditor = (onClose = () => {}) => render(<UndoDeleteProvider><PromptEditor onClose={onClose} /></UndoDeleteProvider>)

async function openAndEdit(text: string) {
  fireEvent.click(await screen.findByText("Coder"))
  const editor = await screen.findByPlaceholderText("Write your prompt...")
  fireEvent.change(editor, { target: { value: text } })
  return editor
}

const twoPrompts = ["Coder", "Writer"].map((name) => ({ slug: name.toLowerCase(), name, includes: [] }))
const listedPrompts = () => screen.getAllByText(/^(Coder|Writer)$/).map((row) => row.textContent)

describe("PromptEditor", () => {
  it("shares the resolved prompts with every tab once a prompt is saved", async () => {
    const tabPrompts = vi.fn()
    const unsubscribe = promptsResource.subscribe(() => tabPrompts(promptsResource.get()))
    renderEditor()

    await openAndEdit("new")
    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(tabPrompts).toHaveBeenCalledWith({ coder: "new" }))
    expect(api.savePrompt).toHaveBeenCalledWith("coder", "new")
    unsubscribe()
  })

  it("keeps the name of a refused new prompt and says why", async () => {
    api.createPrompt.mockRejectedValueOnce(new Error('A prompt is already stored as "coder"'))
    api.savePrompt.mockClear()
    renderEditor()

    fireEvent.click(await screen.findByRole("button", { name: "Create prompt" }))
    const name = screen.getByPlaceholderText("Prompt name...")
    fireEvent.change(name, { target: { value: "Coder!" } })
    fireEvent.keyDown(name, { key: "Enter" })

    expect(await screen.findByRole("alert")).toHaveTextContent("already stored")
    expect(name).toHaveValue("Coder!")
    expect(api.savePrompt).not.toHaveBeenCalled()
  })

  it("shows why a save was refused and keeps the text", async () => {
    api.savePrompt.mockRejectedValueOnce(new Error("Disk full"))
    renderEditor()

    const editor = await openAndEdit("new")
    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    expect(await screen.findByRole("alert")).toHaveTextContent("Disk full")
    expect(editor).toHaveValue("new")
    expect(screen.getByRole("button", { name: "Save" })).toBeEnabled()
  })

  it("stays open when closed during a save that is then refused, and closes after that", async () => {
    const save = Promise.withResolvers<void>()
    api.savePrompt.mockReturnValueOnce(save.promise)
    const onClose = vi.fn()
    renderEditor(onClose)

    const editor = await openAndEdit("new")
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    await act(async () => save.reject(new Error("Disk full")))

    expect(await screen.findByRole("alert")).toHaveTextContent("Disk full")
    expect(editor).toHaveValue("new")
    expect(onClose).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    await waitFor(() => expect(onClose).toHaveBeenCalledOnce())
  })

  it.each([
    ["Escape", (editor: HTMLElement) => fireEvent.keyDown(editor, { key: "Escape" })],
    ["a click beside the window", () => fireEvent.click(screen.getByRole("dialog").parentElement!)],
  ])("saves changed text before it closes on %s", async (_way, leave) => {
    api.savePrompt.mockClear()
    const onClose = vi.fn()
    renderEditor(onClose)

    leave(await openAndEdit("new"))

    await waitFor(() => expect(onClose).toHaveBeenCalledOnce())
    expect(api.savePrompt).toHaveBeenCalledWith("coder", "new")
  })

  it("saves changed text before it opens another prompt", async () => {
    api.savePrompt.mockClear()
    api.fetchPromptList.mockResolvedValueOnce(twoPrompts)
    renderEditor()

    const editor = await openAndEdit("new")
    fireEvent.click(screen.getByText("Writer"))

    await waitFor(() => expect(editor).toHaveValue("old"))
    expect(api.savePrompt).toHaveBeenCalledWith("coder", "new")
  })

  it("stays on the prompt when saving it on leaving is refused", async () => {
    api.savePrompt.mockRejectedValueOnce(new Error("Disk full"))
    api.fetchPromptList.mockResolvedValueOnce(twoPrompts)
    renderEditor()

    const editor = await openAndEdit("new")
    fireEvent.click(screen.getByText("Writer"))

    expect(await screen.findByRole("alert")).toHaveTextContent("Disk full")
    expect(editor).toHaveValue("new")
  })

  it("keeps text typed during a save unsaved, and saves it on leaving", async () => {
    const save = Promise.withResolvers<void>()
    api.savePrompt.mockClear()
    api.savePrompt.mockReturnValueOnce(save.promise)
    const onClose = vi.fn()
    renderEditor(onClose)

    const editor = await openAndEdit("new")
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    fireEvent.change(editor, { target: { value: "newer" } })
    await act(async () => save.resolve())
    expect(screen.getByRole("button", { name: "Save" })).toBeEnabled()

    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    await waitFor(() => expect(onClose).toHaveBeenCalledOnce())
    expect(api.savePrompt).toHaveBeenLastCalledWith("coder", "newer")
  })

  it("shows why the list cannot be read until a refresh succeeds", async () => {
    api.fetchPromptList.mockRejectedValueOnce(new Error("Storage unavailable"))
    renderEditor()
    expect(await screen.findByRole("alert")).toHaveTextContent("Storage unavailable")

    fireEvent.click(screen.getByRole("button", { name: "Refresh prompts" }))
    expect(await screen.findByText("Coder")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("shows why a prompt cannot be read", async () => {
    api.fetchPromptRaw.mockRejectedValueOnce(new Error("Prompt not found"))
    renderEditor()

    fireEvent.click(await screen.findByText("Coder"))
    expect(await screen.findByRole("alert")).toHaveTextContent("Prompt not found")
  })

  it("takes a refused order back and shows why", async () => {
    api.fetchPromptList.mockResolvedValueOnce(twoPrompts)
    api.savePromptOrder.mockRejectedValueOnce(new Error("Storage unavailable"))
    renderEditor()

    const coder = await screen.findByText("Coder")
    fireEvent.dragStart(coder)
    fireEvent.dragEnter(screen.getByText("Writer"))
    expect(listedPrompts()).toEqual(["Writer", "Coder"])
    fireEvent.dragEnd(coder)

    expect(await screen.findByRole("alert")).toHaveTextContent("Storage unavailable")
    expect(listedPrompts()).toEqual(["Coder", "Writer"])
  })
})
