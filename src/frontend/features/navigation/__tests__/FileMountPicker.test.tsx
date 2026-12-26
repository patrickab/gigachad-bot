// The dialog that mounts a directory or clones a git link: browsing, completing, confirming and what it shows on failure.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { FileMountPicker } from "@/features/navigation/FileMountPicker"
import type { DirectoryListing } from "@/lib/domain/files"

const tree: Record<string, DirectoryListing> = {
  "~": { path: "/home/noob", parent: "/home", directories: [".config", "git"] },
  "/home/noob/git/": { path: "/home/noob/git", parent: "/home/noob", directories: ["gigachad-bot"] },
  "/home/noob/git/gigachad-bot/": { path: "/home/noob/git/gigachad-bot", parent: "/home/noob/git", directories: [] },
  "/home/noob/": { path: "/home/noob", parent: "/home", directories: [".config", "git"] },
  "/home/noob/git": { path: "/home/noob/git", parent: "/home/noob", directories: ["gigachad-bot"] },
  "/home/noob/git/gigachad-bot": { path: "/home/noob/git/gigachad-bot", parent: "/home/noob/git", directories: [] },
  "/home/noob": { path: "/home/noob", parent: "/home", directories: [".config", "git"] },
}

const api = vi.hoisted(() => ({
  browseDirectories: vi.fn(async (path: string) => {
    const listing = tree[path]
    if (!listing) throw new Error(`Not a directory: ${path}`)
    return listing
  }),
}))
vi.mock("@/lib/client/api", () => api)

describe("FileMountPicker", () => {
  beforeEach(() => { api.browseDirectories.mockClear() })

  it("starts at home, opens a clicked directory, goes up, and mounts the path on Enter", async () => {
    const onConfirm = vi.fn(async () => {})
    const onClose = vi.fn()
    render(<FileMountPicker open onClose={onClose} onConfirm={onConfirm} onClone={vi.fn()} />)
    const input = screen.getByLabelText("File mount path")
    await waitFor(() => expect(input).toHaveValue("/home/noob/"))

    fireEvent.click(screen.getByRole("button", { name: "git" }))
    await waitFor(() => expect(input).toHaveValue("/home/noob/git/"))
    // The dialog may still be fading in
    await waitFor(() => expect(screen.getByRole("button", { name: "gigachad-bot" })).toBeVisible())
    expect(input).toHaveFocus()

    fireEvent.click(screen.getByRole("button", { name: "Open parent directory" }))
    await waitFor(() => expect(input).toHaveValue("/home/noob/"))
    fireEvent.click(screen.getByRole("button", { name: "git" }))
    await waitFor(() => expect(input).toHaveValue("/home/noob/git/"))

    fireEvent.submit(input)
    await waitFor(() => expect(onConfirm).toHaveBeenCalledWith("/home/noob/git"))
    expect(onClose).toHaveBeenCalled()
  })

  it("filters the typed directory fuzzily, Tab completes the highlight and Enter completes a fragment before adding", async () => {
    const onConfirm = vi.fn(async () => {})
    render(<FileMountPicker open onClose={vi.fn()} onConfirm={onConfirm} onClone={vi.fn()} />)
    const input = screen.getByLabelText("File mount path")
    await waitFor(() => expect(input).toHaveValue("/home/noob/"))

    fireEvent.change(input, { target: { value: "/home/noob/gt" } })
    // The dialog may still be fading in: visible once its entrance ends.
    await waitFor(() => expect(screen.getByRole("button", { name: "git" })).toBeVisible())
    expect(screen.queryByRole("button", { name: ".config" })).toBeNull()

    fireEvent.keyDown(input, { key: "Tab" })
    await waitFor(() => expect(input).toHaveValue("/home/noob/git/"))
    expect(await screen.findByRole("button", { name: "gigachad-bot" })).toBeVisible()

    fireEvent.change(input, { target: { value: "/home/noob/git/gig" } })
    fireEvent.keyDown(input, { key: "Enter" })
    expect(onConfirm).not.toHaveBeenCalled()
    expect(input).toHaveValue("/home/noob/git/gigachad-bot/")
  })

  it.each([
    { action: "mounting", typed: "/nope", failing: "onConfirm", reason: "Not a directory: /nope" },
    { action: "cloning", typed: "https://github.com/owner/repo", failing: "onClone", reason: "Directory already exists: /home/noob/git/repo" },
  ])("keeps the window open and shows the reason when $action fails", async ({ typed, failing, reason }) => {
    const onClose = vi.fn()
    const callbacks = { onConfirm: vi.fn(), onClone: vi.fn(), [failing]: async () => { throw new Error(reason) } }
    render(<FileMountPicker open onClose={onClose} {...callbacks} />)
    const input = screen.getByLabelText("File mount path")
    fireEvent.change(input, { target: { value: typed } })
    fireEvent.submit(input)
    expect(await screen.findByRole("alert")).toHaveTextContent(reason)
    expect(onClose).not.toHaveBeenCalled()
  })

  it("clones a pasted git link instead of mounting it, without browsing it as a directory", async () => {
    const onConfirm = vi.fn(async () => {})
    const onClone = vi.fn(async () => {})
    const onClose = vi.fn()
    render(<FileMountPicker open onClose={onClose} onConfirm={onConfirm} onClone={onClone} />)
    const input = screen.getByLabelText("File mount path")
    await waitFor(() => expect(input).toHaveValue("/home/noob/"))
    api.browseDirectories.mockClear()

    fireEvent.change(input, { target: { value: " git@github.com:owner/repo.git " } })
    expect(screen.getByRole("button", { name: "Clone" })).toBeInTheDocument()
    fireEvent.submit(input)

    await waitFor(() => expect(onClone).toHaveBeenCalledWith("git@github.com:owner/repo.git"))
    expect(onConfirm).not.toHaveBeenCalled()
    expect(api.browseDirectories).not.toHaveBeenCalled()
    expect(screen.queryByRole("alert")).toBeNull()
    expect(onClose).toHaveBeenCalled()
  })
})
