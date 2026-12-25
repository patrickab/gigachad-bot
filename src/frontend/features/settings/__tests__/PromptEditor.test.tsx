import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { PromptEditor } from "@/features/settings/PromptEditor"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { promptsResource } from "@/lib/client"

const api = vi.hoisted(() => ({
  fetchPromptList: vi.fn(async () => [{ slug: "coder", name: "Coder", includes: [] }]),
  fetchPromptBlocks: vi.fn(async () => ({})),
  fetchPromptRaw: vi.fn(async () => ({ content: "old" })),
  savePrompt: vi.fn(async () => {}),
  createPrompt: vi.fn(async () => {}),
  fetchPrompts: vi.fn(async () => ({ coder: "new" })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))

describe("PromptEditor", () => {
  it("shares the resolved prompts with every tab once a prompt is saved", async () => {
    const tabPrompts = vi.fn()
    const unsubscribe = promptsResource.subscribe(() => tabPrompts(promptsResource.get()))
    render(<UndoDeleteProvider><PromptEditor open onClose={() => {}} /></UndoDeleteProvider>)

    fireEvent.click(await screen.findByText("Coder"))
    fireEvent.change(await screen.findByPlaceholderText("Write your prompt..."), { target: { value: "new" } })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(tabPrompts).toHaveBeenCalledWith({ coder: "new" }))
    expect(api.savePrompt).toHaveBeenCalledWith("coder", "new")
    unsubscribe()
  })

  it("keeps the name of a refused new prompt and says why", async () => {
    api.createPrompt.mockRejectedValueOnce(new Error('A prompt is already stored as "coder"'))
    api.savePrompt.mockClear()
    render(<UndoDeleteProvider><PromptEditor open onClose={() => {}} /></UndoDeleteProvider>)

    fireEvent.click(await screen.findByRole("button", { name: "Create prompt" }))
    const name = screen.getByPlaceholderText("Prompt name...")
    fireEvent.change(name, { target: { value: "Coder!" } })
    fireEvent.keyDown(name, { key: "Enter" })

    expect(await screen.findByRole("alert")).toHaveTextContent("already stored")
    expect(name).toHaveValue("Coder!")
    expect(api.savePrompt).not.toHaveBeenCalled()
  })
})
