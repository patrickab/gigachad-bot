// Saving the edited text of an attachment, to its source when it is a reference.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { saveAttachmentEdit } from "@/features/conversation/attachments"
import type { Attachment } from "@/lib/domain/types"

vi.mock("@/lib/client/setup", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getApiBase: () => "https://gigachad-backend.tail8cc40f.ts.net/api",
}))

describe("saveAttachmentEdit", () => {
  const reference: Attachment = { name: "notes.md", mime: "text/markdown", url: "", active: true, vaultPath: "/notes.md", content: "old" }
  const backend = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ status: "ok" }), { headers: { "Content-Type": "application/json" } }))

  beforeEach(() => vi.stubGlobal("fetch", backend))
  afterEach(() => {
    vi.unstubAllGlobals()
    backend.mockClear()
  })

  const sentBody = () => new Response(backend.mock.calls[0][1]?.body ?? (backend.mock.calls[0][0] as Request).body).json()

  it("writes an edit over the attachment's text and takes the stored one", async () => {
    backend.mockResolvedValueOnce(Response.json({ ok: true, content: "theirs and new" }))

    expect(await saveAttachmentEdit(reference, "new")).toMatchObject({ content: "theirs and new" })
    expect(await sentBody()).toEqual({ path: "/notes.md", content: "new", base: "old" })
  })

  it("saves an edit over the base it names, not over the attachment's newer text", async () => {
    backend.mockResolvedValueOnce(Response.json({ ok: true, content: "merged" }))

    await saveAttachmentEdit(reference, "new", "older")
    expect(await sentBody()).toEqual({ path: "/notes.md", content: "new", base: "older" })
  })

  it("rejects an edit the source refuses", async () => {
    backend.mockResolvedValueOnce(Response.json({ detail: "changed" }, { status: 409 }))

    await expect(saveAttachmentEdit(reference, "new")).rejects.toThrow("notes.md changed meanwhile")
  })

  it("refuses an edit of an attachment whose source was deleted and writes nothing", async () => {
    await expect(saveAttachmentEdit({ ...reference, missing: true }, "new")).rejects.toThrow("notes.md")
    expect(backend).not.toHaveBeenCalled()
  })
})
