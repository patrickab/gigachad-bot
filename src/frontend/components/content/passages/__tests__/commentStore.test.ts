import { beforeEach, expect, it, vi } from "vitest"
import type { PassageComment } from "../passage"

const COMMENT: Omit<PassageComment, "id"> = {
  document: { key: "d", name: "d", isReadable: false }, anchor: { quote: "q", before: "", after: "", at: 0, hash: "h" }, text: "q", lines: null, note: "n",
}
const freshStore = async () => { vi.resetModules(); return import("../commentStore") }

const stored = new Map<string, string>()

beforeEach(() => {
  stored.clear()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})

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

it("lets waiting comments follow a renamed file, also those kept with a LaTeX project", async () => {
  const about = (path: string) => ({ ...COMMENT, document: { key: path, name: path, isReadable: true } })
  const before = await freshStore()
  before.addComment("document:/a.md", about("/a.md"))
  before.addComment("document:/tex", about("/tex/main.tex"))
  // Read by no surface since the reload
  vi.stubGlobal("localStorage", { ...localStorage, get length() { return stored.size }, key: (index: number) => [...stored.keys()][index] ?? null })
  const store = await freshStore()
  store.relocateComments((path) => ({ "/a.md": "/b.md", "/tex/main.tex": "/tex/talk.tex" })[path] ?? path)
  expect(store.commentsFor("document:/a.md")).toEqual([])
  expect(store.commentsFor("document:/b.md")).toMatchObject([{ document: { key: "/b.md", name: "/b.md" } }])
  expect(store.commentsFor("document:/tex")).toMatchObject([{ document: { key: "/tex/talk.tex" } }])
})
