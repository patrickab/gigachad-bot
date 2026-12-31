// Which views are open, docked or floating, and how they follow their files, tabs and projects.
import { beforeEach, expect, it, vi } from "vitest"
import { closeView, closeViewsOfTab, dockView, findView, floatOwnView, floatView, floatViewsOfTab, navigateView, openView, openViews, placeView, PUT_AWAY, relocateViewProject, returnView, SIDEBAR_DOCK, watchOpenViews, type SnapParams } from "../openViews"

const listeners = vi.hoisted(() => ({ move: (() => {}) as (move: { from: string; to: string }) => void, removal: (() => {}) as (path: string) => void }))
vi.mock("@/lib/client", () => ({
  onFileMove: (listener: typeof listeners.move) => { listeners.move = listener; return () => {} },
  onFileRemoval: (listener: typeof listeners.removal) => { listeners.removal = listener; return () => {} },
}))

const a = { path: "project/p/a.canvas", projectSlug: "p" }
const b = { path: "note/b.canvas", projectSlug: null }
const open = (params: SnapParams) => openView("canvas", params)
const idOf = (params: SnapParams) => findView("canvas", params)!.id
const watch = (projectOf: (path: string, current: string | null) => string | null = (_, current) => current) => watchOpenViews({ projectOf, showsFile: ({ kind }) => kind !== "plugin" })
const paths = () => openViews.get().map(({ path }) => path)

beforeEach(() => { sessionStorage.clear(); openViews.set([]) })

it("opens a canvas once and raises it when asked again", () => {
  open(a)
  open(b)
  open(a)
  expect(paths()).toEqual([b.path, a.path])
})

it("returns from the side panel to the window's old place", () => {
  open(a)
  const rect = { x: 10, y: 90, width: 400, height: 300 }
  placeView(idOf(a), rect)
  dockView(idOf(a), "t1")
  expect(openViews.get()[0]).toMatchObject({ dockedIn: "t1" })
  open(a)
  expect(openViews.get()[0]).toMatchObject({ dockedIn: null, rect })
})

it("a tab takes several canvases, the sidebar one: the one there before floats again", () => {
  open(a)
  open(b)
  for (const params of [a, b]) dockView(idOf(params), "t1")
  expect(openViews.get()).toMatchObject([{ path: a.path, dockedIn: "t1" }, { path: b.path, dockedIn: "t1" }])
  for (const params of [a, b]) dockView(idOf(params), SIDEBAR_DOCK)
  expect(openViews.get()).toMatchObject([{ path: a.path, dockedIn: null }, { path: b.path, dockedIn: SIDEBAR_DOCK }])
})

it("closes with its tab only what is docked there", () => {
  open(a)
  open(b)
  dockView(idOf(a), "t1")
  closeViewsOfTab("t1")
  expect(paths()).toEqual([b.path])
})

it("brings the open canvases back after a reload", () => {
  open(a)
  const before = openViews.get()
  openViews.set([])
  watch()
  expect(openViews.get()).toEqual(before)
})

it("starts empty from a malformed store", () => {
  sessionStorage.setItem("gigachad:snap-views", "{oops")
  watch()
  expect(paths()).toEqual([])
})

it("follows a renamed canvas and project and drops a deleted one", () => {
  watch(() => null)
  open(a)
  relocateViewProject("p", "q")
  expect(openViews.get()[0]).toMatchObject({ path: "project/q/a.canvas", projectSlug: "q" })
  listeners.move({ from: "project/q/a.canvas", to: "note/a.canvas" })
  expect(openViews.get()[0]).toMatchObject({ path: "note/a.canvas", projectSlug: null })
  listeners.removal("note/a.canvas")
  expect(paths()).toEqual([])
})

it("closing forgets the window", () => {
  open(a)
  closeView(idOf(a))
  expect(paths()).toEqual([])
  expect(sessionStorage.getItem("gigachad:snap-views")).toBe("[]")
})

it("the same path in another kind or project is another view", () => {
  open(a)
  openView("document", a)
  openView("canvas", { ...a, projectSlug: "q" })
  expect(openViews.get()).toHaveLength(3)
})

it("taken out of a tab as a window, a tool shows the project of that tab, not the one it was open for", () => {
  const tool = { path: "", projectSlug: null }
  dockView(openView("factory", { ...tool, repo: "/git/b" }), SIDEBAR_DOCK)
  openView("factory", { ...tool, repo: "/git/a" })
  expect(openViews.get()).toMatchObject([{ dockedIn: null, repo: "/git/a" }])
})

it("keeps its identity while it moves on to another path", () => {
  const id = openView("architecture", { path: "graph/p/", projectSlug: "p" })
  navigateView(id, { path: "graph/p/api.c4" })
  relocateViewProject("p", "q")
  expect(openViews.get()).toMatchObject([{ id, path: "graph/q/api.c4", projectSlug: "q" }])
  floatView(id)
  expect(openViews.get()[0]?.id).toBe(id)
})

it("a file with a plugin's name takes no plugin along", () => {
  watch()
  openView("plugin", { path: "experiments", projectSlug: "p" })
  listeners.removal("experiments")
  expect(paths()).toEqual(["experiments"])
})

it("a tab's own view is put away when closed and goes only with its tab", () => {
  const file = { path: "/a.tex", projectSlug: null }
  floatOwnView("workbench", "t1", file)
  const { id } = openViews.get()[0]
  closeView(id)
  expect(openViews.get()).toMatchObject([{ id, owner: "t1", dockedIn: PUT_AWAY }])

  // Docked in another tab that closes, it is put away too
  dockView(id, "t2")
  closeViewsOfTab("t2")
  expect(openViews.get()).toMatchObject([{ id, dockedIn: PUT_AWAY }])

  returnView(id)
  expect(openViews.get()).toEqual([])
  for (const tabGoes of [closeViewsOfTab, floatViewsOfTab]) {
    floatOwnView("workbench", "t1", file)
    tabGoes("t1")
    expect(openViews.get()).toEqual([])
  }
})
