// The store of passage comments waiting to be sent: kept over a reload, taken for a send, moved with renamed files.
import { expect, it, vi } from "vitest"
import type { PassageComment } from "../passage"

const COMMENT: Omit<PassageComment, "id"> = {
  document: { key: "d", name: "d", isReadable: false }, anchor: { quote: "q", before: "", after: "", at: 0, hash: "h" }, text: "q", lines: null, note: "n",
}
const freshStore = async () => { vi.resetModules(); return import("../commentStore") }

it("keeps comments over a reload, per recipient", async () => {
  const store = await freshStore()
  store.addComment("a", COMMENT)
  const reloaded = await freshStore()
  expect(reloaded.commentsFor("a")).toMatchObject([{ note: "n" }])
  expect(reloaded.commentsFor("b")).toEqual([])
})

it("puts the comments of a failed send back before those written meanwhile", async () => {
  const store = await freshStore()
  store.addComment("a", { ...COMMENT, note: "sent" })
  const { comments, restore } = store.takeComments("a")
  expect(comments).toHaveLength(1)
  expect(store.commentsFor("a")).toEqual([])
  store.addComment("a", { ...COMMENT, note: "later" })
  restore()
  expect(store.commentsFor("a").map(({ note }) => note)).toEqual(["sent", "later"])
})

it("keeps what two tabs write for one recipient, and does not send from one what the other sent", async () => {
  const first = await freshStore()
  const second = await freshStore()
  expect(second.commentsFor("tabs")).toEqual([])
  first.addComment("tabs", { ...COMMENT, note: "first" })
  second.addComment("tabs", { ...COMMENT, note: "second" })
  expect(first.commentsFor("tabs").map(({ note }) => note)).toEqual(["first", "second"])
  first.takeComments("tabs")
  expect(second.takeComments("tabs").comments).toEqual([])
})

it("lets waiting comments follow a renamed file, also those kept with a LaTeX project", async () => {
  const about = (path: string) => ({ ...COMMENT, document: { key: path, name: path, isReadable: true } })
  const before = await freshStore()
  before.addComment("document:/a.md", about("/a.md"))
  before.addComment("document:/tex", about("/tex/main.tex"))
  // Read by no surface since the reload
  const store = await freshStore()
  store.relocateComments((path) => ({ "/a.md": "/b.md", "/tex/main.tex": "/tex/talk.tex" })[path] ?? path)
  expect(store.commentsFor("document:/a.md")).toEqual([])
  expect(store.commentsFor("document:/b.md")).toMatchObject([{ document: { key: "/b.md", name: "/b.md" } }])
  expect(store.commentsFor("document:/tex")).toMatchObject([{ document: { key: "/tex/talk.tex" } }])
})
