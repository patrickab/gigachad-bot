// The phone's source editor: an unsaved edit survives leaving the view, and never hides that the file changed meanwhile.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { SourceEditor } from "@/features/mobile/files/SourceEditor"
import { ApiError } from "@/lib/client"

const disk = vi.hoisted(() => ({ text: "", read: null as Promise<void> | null, announce: (_path: string) => {}, write: vi.fn() }))

vi.mock("@/hooks/useFollowFiles", () => ({ useFollowFiles: (_paths: string[], onChange: (path: string) => void) => { disk.announce = onChange } }))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/client")>()),
  syncCursorReady: async () => {},
  subscribeToChanges: () => () => {},
  loadFileViewerText: async () => { await disk.read; return disk.text },
  writeRootFile: disk.write,
}))

const stored = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => { stored.set(key, value) },
  removeItem: (key: string) => { stored.delete(key) },
})

const CHANGED_NOTE = /changed on disk/
const pressSave = () => fireEvent.click(screen.getByRole("button", { name: "Save" }))

async function openEditor() {
  const view = render(<SourceEditor path="/work/main.tex" />)
  const field = await screen.findByLabelText<HTMLTextAreaElement>("Source")
  return { field, leave: view.unmount }
}

async function editAndLeave(text: string) {
  const { field, leave } = await openEditor()
  fireEvent.change(field, { target: { value: text } })
  leave()
}

describe("SourceEditor", () => {
  beforeEach(() => {
    stored.clear()
    disk.text = "one"
    disk.write.mockReset().mockImplementation(async (_path: string, text: string) => { disk.text = text })
  })

  it("saves over the text the edit was made from and shows what was merged, also when the change went unnoticed", async () => {
    const { field } = await openEditor()
    fireEvent.change(field, { target: { value: "one\nmine" } })
    disk.text = "theirs\none"
    disk.write.mockResolvedValueOnce("theirs\none\nmine")
    pressSave()
    await waitFor(() => expect(field.value).toBe("theirs\none\nmine"))
    expect(disk.write).toHaveBeenCalledExactlyOnceWith("/work/main.tex", "one\nmine", "one")
  })

  it("saves a restored edit over the text it began from, not over the one just read", async () => {
    await editAndLeave("one two")
    disk.text = "other"
    await openEditor()
    await screen.findByText(CHANGED_NOTE)
    pressSave()
    await waitFor(() => expect(disk.write).toHaveBeenCalledExactlyOnceWith("/work/main.tex", "one two", "one"))
  })

  describe("after a save refused for a change in the same lines", () => {
    async function openRefused() {
      await editAndLeave("mine")
      disk.text = "theirs"
      const { field } = await openEditor()
      await screen.findByText(CHANGED_NOTE)
      disk.write.mockRejectedValueOnce(new ApiError("Not saved, save again to replace", 409))
      pressSave()
      await screen.findByText("Not saved, save again to replace")
      expect(field.value).toBe("mine")
      return field
    }

    it("saves the user's own text over the file's version on the next save", async () => {
      await openRefused()
      pressSave()
      await waitFor(() => expect(disk.write).toHaveBeenLastCalledWith("/work/main.tex", "mine", "theirs"))
      await waitFor(() => expect(screen.queryByRole("button", { name: /Sav/ })).toBeNull())
    })

    it("takes the file's version on discard", async () => {
      const field = await openRefused()
      fireEvent.click(screen.getByRole("button", { name: "Discard" }))
      await waitFor(() => expect(field.value).toBe("theirs"))
      expect(screen.queryByText("Not saved, save again to replace")).toBeNull()
      expect(stored.size).toBe(0)
    })
  })

  it("restores an unsaved edit after the view was left", async () => {
    await editAndLeave("one two")
    const { field } = await openEditor()
    await waitFor(() => expect(field.value).toBe("one two"))
    expect(screen.queryByText(CHANGED_NOTE)).toBeNull()
    expect(disk.text).toBe("one")
  })

  it("says so when the file changed while the edit was away", async () => {
    await editAndLeave("one two")
    disk.text = "other"
    const { field } = await openEditor()
    await screen.findByText(CHANGED_NOTE)
    expect(field.value).toBe("one two")
  })

  it("still says so after the restored edit was typed on and left again", async () => {
    await editAndLeave("one two")
    disk.text = "other"
    const second = await openEditor()
    await screen.findByText(CHANGED_NOTE)
    fireEvent.change(second.field, { target: { value: "one two three" } })
    second.leave()
    const { field } = await openEditor()
    await screen.findByText(CHANGED_NOTE)
    expect(field.value).toBe("one two three")
  })

  it("restores the edit with a followed change after the first read failed", async () => {
    await editAndLeave("one two")
    disk.read = Promise.reject(new TypeError("connection lost"))
    render(<SourceEditor path="/work/main.tex" />)
    await screen.findByText("Could not load the file")
    disk.read = null
    disk.text = "other"
    await act(async () => disk.announce("/work/main.tex"))
    expect((await screen.findByLabelText<HTMLTextAreaElement>("Source")).value).toBe("one two")
    expect(screen.getByText(CHANGED_NOTE)).toBeInTheDocument()
  })

  it("forgets an edit the file already holds", async () => {
    await editAndLeave("one two")
    disk.text = "one two"
    const same = await openEditor()
    await waitFor(() => expect(stored.size).toBe(0))
    same.leave()
    disk.text = "later"
    const { field } = await openEditor()
    expect(field.value).toBe("later")
    expect(screen.queryByText(CHANGED_NOTE)).toBeNull()
  })

  it("takes no typing while it reads the file's version again", async () => {
    const { field } = await openEditor()
    fireEvent.change(field, { target: { value: "dropped" } })
    const reading = Promise.withResolvers<void>()
    disk.read = reading.promise
    fireEvent.click(screen.getByRole("button", { name: "Discard" }))
    expect(field.readOnly).toBe(true)
    disk.read = null
    await act(async () => reading.resolve())
    await waitFor(() => expect(field.readOnly).toBe(false))
  })

  it("keeps nothing once the edit is saved or discarded", async () => {
    const first = await openEditor()
    fireEvent.change(first.field, { target: { value: "saved" } })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(disk.text).toBe("saved"))
    await waitFor(() => expect(screen.queryByRole("button", { name: /Sav/ })).toBeNull())
    fireEvent.change(first.field, { target: { value: "dropped" } })
    fireEvent.click(screen.getByRole("button", { name: "Discard" }))
    first.leave()
    const { field } = await openEditor()
    expect(field.value).toBe("saved")
    expect(stored.size).toBe(0)
  })
})
