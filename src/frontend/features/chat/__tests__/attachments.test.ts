// A message's attachments: normalized, read again from their source, with the text parsed from uploads, and edited.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { applyReferenceReads, buildAttachedSend, deactivateSentImages, deleteOwnUpload, liveReferencePaths, normalizeAttachment, readReferences, saveAttachmentEdit, withAttachments, withParsedAttachments, type AttachReference } from "@/features/chat/attachments"
import { ApiError } from "@/lib/client"
import type { Attachment, Message } from "@/lib/domain/types"

vi.mock("@/lib/client/setup", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getApiBase: () => "https://gigachad-backend.tail8cc40f.ts.net/api",
}))

describe("normalizeAttachment", () => {
  it.each<{ name: string; stale: Omit<Attachment, "active">; chatId: string; slug: string | null; path: string }>([
    {
      // Deliberately mismatched chat_id/slug: a branched or moved chat's stored
      // path is the only reliable locator, so it must win over any (chatId,
      // slug) reconstruction that would guess a different, nonexistent path.
      name: "a persisted upload URL, keeping its path",
      stale: { name: "image.png", mime: "image/png", url: "http://127.0.0.1:8001/chat-histories/my-project/_uploads/chat-123/image.png" },
      chatId: "some-other-chat-id",
      slug: "different-project",
      path: "/chat-histories/my-project/_uploads/chat-123/image.png",
    },
    {
      name: "a file root attachment's fileviewer URL, preserving its query",
      stale: { name: "doc.pdf", mime: "application/pdf", url: "http://127.0.0.1:8001/api/fileviewer/raw?path=%2Fold%2Fpath.pdf", vaultPath: "/nextcloud/vault/doc.pdf" },
      chatId: "chat-123",
      slug: null,
      path: "/api/fileviewer/raw?path=%2Fold%2Fpath.pdf",
    },
    {
      name: "a missing PDF's URL, which names its library copy",
      stale: { name: "doc.pdf", mime: "application/pdf", url: "http://127.0.0.1:8001/api/fileviewer/raw?path=PDFs%2Fdoc.pdf", vaultPath: "/gone/doc.pdf", missing: true },
      chatId: "chat-123",
      slug: null,
      path: "/api/fileviewer/raw?path=PDFs%2Fdoc.pdf",
    },
  ])("rebases onto the current API origin $name", ({ stale, chatId, slug, path }) => {
    const fresh = normalizeAttachment({ ...stale, active: true }, chatId, slug)

    expect(fresh.url).toBe(`https://gigachad-backend.tail8cc40f.ts.net${path}`)
  })

  it("loads a project document from its current key though its stored URL names the old one", () => {
    const renamed: Attachment = {
      name: "plot.png",
      mime: "image/png",
      url: "http://127.0.0.1:8001/api/fileviewer/raw?path=project%2Fold%2Fdocument%2Fplot.png",
      vaultPath: "project/new/document/plot.png",
      active: true,
    }

    const fresh = normalizeAttachment(renamed, "chat-123", "new")

    expect(fresh.url).toBe("https://gigachad-backend.tail8cc40f.ts.net/api/fileviewer/raw?path=project%2Fnew%2Fdocument%2Fplot.png")
  })

  it("falls back to (chatId, slug) reconstruction only when there is no stored URL", () => {
    const bare: Attachment = { name: "image.png", mime: "image/png", url: "", active: true }

    const fresh = normalizeAttachment(bare, "chat-123", "my-project")

    expect(fresh.url).toBe(
      "https://gigachad-backend.tail8cc40f.ts.net/api/assets/attachment/project/my-project/chat/chat-123/image.png",
    )
  })
})

describe("reference refresh", () => {
  const reference = (vaultPath: string, content: string): Attachment => ({ name: "notes.md", mime: "text/markdown", url: "", active: true, vaultPath, content })
  const asked = (path: string): Message => withAttachments({ role: "user", content: "q" }, [reference(path, "old")])
  // What a send does: re-read the chat's live references, then patch them in.
  const refresh = async (messages: Message[], read: AttachReference) =>
    applyReferenceReads(messages, await readReferences(liveReferencePaths(messages.flatMap((m) => m.attachments ?? [])), read))

  it("puts the source's current text into every earlier message the model reads", async () => {
    const history: Message[] = [asked("/notes.md"), { role: "assistant", content: "a" }, asked("/notes.md")]
    const read = vi.fn(async (path: string): Promise<Attachment> => ({ ...reference(path, "new"), url: "fresh" }))

    const refreshed = await refresh(history, read)

    expect(read).toHaveBeenCalledTimes(1)
    expect(refreshed[0].hiddenContent).toContain("new")
    expect(refreshed[2].hiddenContent).not.toContain("old")
    expect(refreshed[1]).toBe(history[1])
  })

  it("follows a moved file to its new path", async () => {
    const refreshed = await refresh([asked("/old/notes.md")], async () => reference("/new/notes.md", "moved"))

    expect(refreshed[0].attachments?.[0].vaultPath).toBe("/new/notes.md")
  })

  it("keeps the last known text of a vanished source and marks it missing", async () => {
    const refreshed = await refresh([asked("/gone.md")], async () => { throw new ApiError("gone", 404) })

    expect(refreshed[0].attachments?.[0]).toMatchObject({ missing: true, content: "old" })
    expect(refreshed[0].hiddenContent).toContain("old")
  })

  it("does not mark a source missing when the backend merely failed", async () => {
    const refreshed = await refresh([asked("/notes.md")], async () => { throw new ApiError("down", 500) })

    expect(refreshed[0].attachments?.[0].missing).toBeUndefined()
  })

  it("leaves inactive and missing references alone on a send, but re-reading one by path revives it", async () => {
    const missing = withAttachments({ role: "user", content: "q" }, [{ ...reference("/gone.md", "old"), missing: true }])
    const inactive = withAttachments({ role: "user", content: "q" }, [{ ...reference("/off.md", "old"), active: false }])
    const read = vi.fn(async (path: string) => reference(path, "back"))

    const sent = await refresh([missing, inactive], read)
    const previewed = applyReferenceReads([missing, inactive], await readReferences(["/gone.md"], read))

    expect(sent).toEqual([missing, inactive])
    expect(previewed[0].attachments?.[0]).toMatchObject({ content: "back", missing: undefined })
    expect(read).toHaveBeenCalledTimes(1)
  })
})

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

describe("deleteOwnUpload", () => {
  const ASSETS = "https://gigachad-backend.tail8cc40f.ts.net/api/assets"
  const image = (url: string, vaultPath?: string): Attachment => ({ name: "img-01.png", mime: "image/png", url, active: true, vaultPath })

  afterEach(() => vi.unstubAllGlobals())

  /** Remove `attachment` from chat "open" in project "new" while `stored` uploads exist, each as `<slug>/<chat>/<name>`; the ones left. */
  async function uploadsLeft(attachment: Attachment, stored: string[]): Promise<string[]> {
    const left = new Set(stored)
    vi.stubGlobal("fetch", async (url: string) => {
      const { pathname, searchParams } = new URL(url)
      const [, chatId, name] = /\/chat\/([^/]+)\/att\/(.+)$/.exec(pathname) ?? []
      const deleted = left.delete(`${searchParams.get("slug") ?? ""}/${chatId}/${decodeURIComponent(name)}`)
      return Response.json(deleted ? { status: "ok" } : { detail: "File not found" }, { status: deleted ? 200 : 404 })
    })
    await deleteOwnUpload(attachment, "open", "new")
    return [...left]
  }

  const own = "new/open/img-01.png"
  it.each<{ name: string; attachment: Attachment; stored: string[]; left: string[] }>([
    { name: "the open chat's own upload", attachment: image(`${ASSETS}/attachment/project/new/chat/open/img-01.png`), stored: [own], left: [] },
    { name: "the own upload after a project rename", attachment: image(`${ASSETS}/attachment/project/old/chat/open/img-01.png`), stored: [own], left: [] },
    {
      name: "the shown one of two own uploads after the chat moved into a project",
      attachment: image(`${ASSETS}/attachment/chat/open/img-01.png`), stored: ["/open/img-01.png", own], left: [own],
    },
    { name: "nothing for another chat's upload of the same name", attachment: image(`${ASSETS}/attachment/project/new/chat/parent/img-01.png`), stored: ["new/parent/img-01.png", own], left: ["new/parent/img-01.png", own] },
    { name: "nothing for a live reference", attachment: image("https://host/api/fileviewer/raw?path=%2Fimg-01.png", "/img-01.png"), stored: [own], left: [own] },
    { name: "the own upload of that name without an upload URL", attachment: image(""), stored: [own], left: [] },
  ])("deletes $name", async ({ attachment, stored, left }) => {
    expect(await uploadsLeft(attachment, stored)).toEqual(left)
  })
})

describe("withParsedAttachments", () => {
  it("never parses a PDF whose extraction was declined", async () => {
    const pdf = (name: string, noExtract?: boolean): Attachment => ({ name, mime: "application/pdf", url: "", active: true, noExtract })
    const parse = vi.fn(async (_chatId: string, names: string[]) => names.map((name) => ({ name, parsedMd: `# ${name}`, extractionFailed: false })))

    const parsed = await withParsedAttachments([pdf("kept.pdf"), pdf("declined.pdf", true)], "c1", null, parse)

    expect(parse).toHaveBeenCalledWith("c1", ["kept.pdf"], null)
    expect(parsed.map((a) => a.parsedMd)).toEqual(["# kept.pdf", undefined])
  })

  const reference: Attachment = { name: "paper.pdf", mime: "application/pdf", url: "", active: true, vaultPath: "/paper.pdf", extractionFailed: true }
  const neverParse = async (): Promise<never> => { throw new Error("A reference is never parsed") }

  it("rejects a reference whose PDF extraction failed, naming the file", async () => {
    await expect(withParsedAttachments([reference], "c1", null, neverParse)).rejects.toThrow("Text extraction failed: paper.pdf")
  })

  it.each<{ name: string; exemption: Partial<Attachment> }>([
    { name: "that carries text", exemption: { parsedMd: "# paper" } },
    { name: "switched off", exemption: { active: false } },
    { name: "attached without text extraction", exemption: { noExtract: true } },
  ])("accepts a failed reference $name", async ({ exemption }) => {
    const exempt = { ...reference, ...exemption }

    expect(await withParsedAttachments([exempt], "c1", null, neverParse)).toEqual([exempt])
  })

  it.each([true, false])("takes over from a re-read whether the extraction failed: %s", async (extractionFailed) => {
    const reads = await readReferences(["/paper.pdf"], async () => ({ ...reference, extractionFailed }))

    const [reread] = applyReferenceReads([withAttachments({ role: "user", content: "q" }, [{ ...reference, extractionFailed: !extractionFailed }])], reads)

    expect(reread.attachments?.[0].extractionFailed).toBe(extractionFailed)
  })
})

describe("buildAttachedSend", () => {
  const failingParse = async (_chatId: string, names: string[]) => names.map((name) => ({ name, parsedMd: null, extractionFailed: true }))
  const send = (noExtract?: boolean) => buildAttachedSend({
    text: "Summarize",
    attachments: [{ name: "paper.pdf", mime: "application/pdf", url: "", active: true, noExtract }],
    priorMessages: [],
    chatId: "c1",
    slug: null,
    baseParams: { model: "m", system_prompt: "" },
  }, failingParse)

  it("rejects a send whose PDF extraction failed", async () => {
    await expect(send()).rejects.toThrow("paper.pdf")
  })

  it("sends a PDF whose extraction was declined without its text", async () => {
    expect((await send(true)).request.user_msg).toBe("Summarize")
  })
})

describe("images of a request", () => {
  const image = (uploadPath: string, active = true): Attachment => ({
    name: "img-01.png", mime: "image/png", url: `https://gigachad-backend.tail8cc40f.ts.net/api/assets/${uploadPath}`, active,
  })
  const asked = (...attachments: Attachment[]): Message => ({ role: "user", content: "q", attachments })
  const requestImages = async (priorMessages: Message[], attachments: Attachment[]) => (await buildAttachedSend({
    text: "Compare", attachments, priorMessages, chatId: "branch", slug: "my proj", baseParams: { model: "m" },
  }, async () => [])).request.img_paths

  it("names each image by its own upload when two chats share a name", async () => {
    const paths = await requestImages([asked(image("attachment/chat/parent/img-01.png"))], [image("attachment/project/my%20proj/chat/branch/img-01.png")])

    expect(paths).toEqual(["attachment/chat/parent/img-01.png", "attachment/project/my proj/chat/branch/img-01.png"])
  })

  it("leaves out a referenced file, whose name could be another upload of the chat", async () => {
    const reference: Attachment = { ...image(""), url: "https://host/api/fileviewer/raw?path=%2Fimg-01.png", vaultPath: "/img-01.png" }

    expect(await requestImages([], [reference])).toEqual([])
  })

  it("switches off only the sent one of two images of one name", () => {
    const messages = [asked(image("attachment/chat/parent/img-01.png")), asked(image("attachment/chat/branch/img-01.png"))]

    const after = deactivateSentImages(messages, ["attachment/chat/branch/img-01.png"])

    expect(after.map((message) => message.attachments?.[0].active)).toEqual([true, false])
  })
})
