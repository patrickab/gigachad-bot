// The rules of the open tabs, without a view: what opening, moving, renaming and deleting an item does to them.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { newPiItem, piThreadOf, showingItem, shownItem, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import { factoryItem } from "@/features/factory/items"
import { nextTab, parseSavedTabs, relocatedTab, renamedTab, tabLocation, tabShowingItem, tabsAfterRemoval, texBufferShown, texProjectTab } from "../tabs"

const tabWith = (item: WorkspaceItem) => ({ ...nextTab(), ...showingItem(item) })

describe("relocatedTab", () => {
  it("moves an open workbench file with its project folder", () => {
    const tab = tabWith({ kind: "workbench", path: "/data/workbench/latex/old/thesis/thesis.tex", projectSlug: "old" })
    const moved = relocatedTab(tab, "old", "new")
    expect(moved.projectSlug).toBe("new")
    expect(moved.workspaceItem).toEqual({ kind: "workbench", path: "/data/workbench/latex/new/thesis/thesis.tex", projectSlug: "new" })
  })

  it("moves a workbench file opened outside the project", () => {
    const tab = tabWith({ kind: "workbench", path: "/data/workbench/markdown/old/plan/plan.md", projectSlug: null })
    expect(relocatedTab(tab, "old", "new").workspaceItem?.path).toBe("/data/workbench/markdown/new/plan/plan.md")
  })

  it("still moves a stored key that has not been prepared yet", () => {
    const tab = tabWith({ kind: "workbench", path: "project/old/document/plan.md", projectSlug: "old" })
    expect(relocatedTab(tab, "old", "new").workspaceItem?.path).toBe("project/new/document/plan.md")
  })

  it("leaves other projects' files and look-alike paths alone", () => {
    const other = tabWith({ kind: "workbench", path: "/data/workbench/latex/other/thesis/thesis.tex", projectSlug: "other" })
    expect(relocatedTab(other, "old", "new")).toBe(other)
    const lookAlike = tabWith({ kind: "workbench", path: "/home/me/notes/latex/old/thesis.tex", projectSlug: null })
    expect(relocatedTab(lookAlike, "old", "new")).toBe(lookAlike)
  })
})

describe("renamedTab", () => {
  const OLD = "/data/workbench/latex/proj/thesis/thesis.tex"
  const NEW = "/data/workbench/latex/proj/thesis/paper.tex"

  it("moves a workbench file and remembers the path its editor session opened with", () => {
    const tab = tabWith({ kind: "workbench", path: OLD, projectSlug: "proj" })
    const renamed = renamedTab(tab, OLD, NEW)
    expect(renamed.workspaceItem).toEqual({ kind: "workbench", path: NEW, projectSlug: "proj", sessionKey: OLD })
    expect(renamedTab(renamed, NEW, "/data/workbench/latex/proj/thesis/final.tex").workspaceItem?.sessionKey).toBe(OLD)
  })

  it("moves a stored document and a mounted file without a session key", () => {
    const stored = tabWith({ kind: "document", path: "project/proj/document/notes.md", projectSlug: "proj" })
    expect(renamedTab(stored, "project/proj/document/notes.md", "project/proj/document/ideas.md").workspaceItem).toEqual({ kind: "document", path: "project/proj/document/ideas.md", projectSlug: "proj" })
    const mounted = tabWith({ kind: "document", path: "/src/a.md", projectSlug: null })
    expect(renamedTab(mounted, "/src/a.md", "/src/b.md").workspaceItem).toEqual({ kind: "document", path: "/src/b.md", projectSlug: null })
  })

  it.each([
    ["another project", "project/next/document/notes.md", "next"],
    ["the loose notes", "note/notes.md", null],
    ["a folder on disk", "/mnt/docs/notes.md", "proj"],
  ])("moves a document to %s with its project", (_target, path, projectSlug) => {
    const stored = tabWith({ kind: "document", path: "project/proj/document/notes.md", projectSlug: "proj" })
    expect(renamedTab(stored, "project/proj/document/notes.md", path)).toMatchObject({ projectSlug, workspaceItem: { path, projectSlug } })
  })

  it("gives a loose note the project it is moved into", () => {
    const note = tabWith({ kind: "document", path: "note/notes.md", projectSlug: null })
    expect(renamedTab(note, "note/notes.md", "project/proj/document/notes.md")).toMatchObject({ projectSlug: "proj", workspaceItem: { projectSlug: "proj" } })
  })

  it("keeps the project of a chat that covers the moved item", () => {
    const covered = { ...tabWith({ kind: "document", path: "project/proj/document/notes.md", projectSlug: "proj" }), itemHidden: true }
    expect(renamedTab(covered, "project/proj/document/notes.md", "project/next/document/notes.md")).toMatchObject({ projectSlug: "proj", workspaceItem: { projectSlug: "next" } })
  })

  it("leaves tabs of other files and kinds alone", () => {
    const other = tabWith({ kind: "document", path: "project/proj/document/other.md", projectSlug: "proj" })
    expect(renamedTab(other, "project/proj/document/notes.md", "project/proj/document/ideas.md")).toBe(other)
  })

  it("drops the session key when the project folder moves", () => {
    const renamed = renamedTab(tabWith({ kind: "workbench", path: OLD, projectSlug: "proj" }), OLD, NEW)
    expect(relocatedTab(renamed, "proj", "next").workspaceItem?.sessionKey).toBeUndefined()
  })
})

describe("tabsAfterRemoval", () => {
  const FOLDER = "/data/workbench/latex/proj/paper"
  const workbench = tabWith({ kind: "workbench", path: `${FOLDER}/paper.tex`, projectSlug: "proj", texFolder: FOLDER })
  const image = tabWith({ kind: "document", path: `${FOLDER}/imgs/figure.png`, projectSlug: "proj" })
  const note = tabWith({ kind: "document", path: "project/proj/document/notes.md", projectSlug: "proj" })
  const lookAlike = tabWith({ kind: "document", path: `${FOLDER}-copy/figure.png`, projectSlug: "proj" })
  const fresh = () => nextTab()

  it("closes the tabs showing a deleted folder's files and its workbench, even one showing another buffer of it", () => {
    const elsewhere = { ...workbench, workspaceItem: { ...workbench.workspaceItem!, path: "/data/workbench/latex/proj/other/refs.bib", texFolder: FOLDER } }
    const result = tabsAfterRemoval([note, workbench, image, elsewhere, lookAlike], FOLDER, note.id, fresh)
    expect(result.tabs).toEqual([note, lookAlike])
    expect(result.activeId).toBe(note.id)
  })

  it("closes the tab showing a deleted file and only that one", () => {
    const result = tabsAfterRemoval([note, workbench, image], `${FOLDER}/imgs/figure.png`, image.id, fresh)
    expect(result.tabs).toEqual([note, workbench])
    expect(result.activeId).toBe(workbench.id)
  })

  it("shows the nearest remaining tab before a closed active one, else the first", () => {
    expect(tabsAfterRemoval([note, workbench, image, lookAlike], FOLDER, image.id, fresh).activeId).toBe(note.id)
    expect(tabsAfterRemoval([workbench, image, note], FOLDER, workbench.id, fresh).activeId).toBe(note.id)
  })

  it("replaces the last tab with a fresh one and leaves untouched tabs identical", () => {
    const only = tabsAfterRemoval([workbench, image], FOLDER, workbench.id, fresh)
    expect(only.tabs).toHaveLength(1)
    expect(only.tabs[0]).toMatchObject({ workspaceItem: null, itemHidden: false })
    expect(only.activeId).toBe(only.tabs[0].id)

    const tabs = [note, lookAlike, { ...nextTab() }]
    expect(tabsAfterRemoval(tabs, FOLDER, note.id, fresh)).toEqual({ tabs, activeId: note.id })
    expect(tabsAfterRemoval(tabs, FOLDER, note.id, fresh).tabs).toBe(tabs)
  })

  it("keeps every tab for an empty or root path", () => {
    const tabs = [workbench, image]
    for (const path of ["", "/"]) expect(tabsAfterRemoval(tabs, path, workbench.id, fresh).tabs).toBe(tabs)
  })
})

describe("texProjectTab", () => {
  const FOLDER = "/repo/paper"
  const project = tabWith({ kind: "workbench", path: `${FOLDER}/main.tex`, projectSlug: null, texFolder: FOLDER })
  const open = (path: string): WorkspaceItem => ({ kind: "workbench", path, projectSlug: null })

  it("finds the workbench tab whose project folder holds a LaTeX file", () => {
    expect(texProjectTab([nextTab(), project], open(`${FOLDER}/refs.bib`), "")).toBe(project)
    expect(texProjectTab([project], open(`${FOLDER}/chapters/intro.tex`), "")).toBe(project)
  })

  it("prefers the active tab among several showing the project", () => {
    const second = tabWith({ kind: "workbench", path: `${FOLDER}/main.tex`, projectSlug: null, texFolder: FOLDER })
    expect(texProjectTab([project, second], open(`${FOLDER}/refs.bib`), second.id)).toBe(second)
  })

  it("ignores files outside the folder, look-alike folders, other kinds and tabs without a folder", () => {
    expect(texProjectTab([project], open("/repo/paper-2/refs.bib"), "")).toBeUndefined()
    expect(texProjectTab([project], open(`${FOLDER}/notes.md`), "")).toBeUndefined()
    expect(texProjectTab([project], { kind: "document", path: `${FOLDER}/refs.bib`, projectSlug: null }, "")).toBeUndefined()
    const unresolved = tabWith({ kind: "workbench", path: `${FOLDER}/main.tex`, projectSlug: null })
    expect(texProjectTab([unresolved], open(`${FOLDER}/refs.bib`), "")).toBeUndefined()
  })
})

describe("texBufferShown", () => {
  it("moves the item to the file and keeps its session, chat and folder", () => {
    const tab = { ...tabWith({ kind: "workbench", path: "/repo/paper/main.tex", projectSlug: "proj", texFolder: "/repo/paper", chat: { sessionId: "p1" } }), itemHidden: true }
    const shown = texBufferShown(tab, "/repo/paper/refs.bib")
    expect(shownItem(shown)?.kind).toBe("workbench")
    expect(shown.workspaceItem).toEqual({
      kind: "workbench", path: "/repo/paper/refs.bib", projectSlug: "proj", texFolder: "/repo/paper", chat: { sessionId: "p1" }, sessionKey: "/repo/paper/main.tex",
    })
    expect(texBufferShown(shown, "/repo/paper/other.tex").workspaceItem?.sessionKey).toBe("/repo/paper/main.tex")
  })
})

const threadPiItem = (threadId: string | null): WorkspaceItem => ({ kind: "pi", path: "repo", projectSlug: null, pi: { threadId, repo: "repo" } })
const legacyPiItem = (sessionId: string): WorkspaceItem => ({ kind: "pi", path: "repo", projectSlug: null, pi: { sessionId, repo: "repo" } })
const piTab = (item: WorkspaceItem) => ({ ...nextTab(), ...showingItem(item) })

describe("tabShowingItem", () => {
  it("reuses the tab of the same plugin, not of its namesake in another project", () => {
    const plugin: WorkspaceItem = { kind: "plugin", path: "lab", projectSlug: "frog" }
    const [frog, toad] = [tabWith(plugin), tabWith({ ...plugin, projectSlug: "toad" })]
    expect(tabShowingItem([toad, frog], plugin, "")).toBe(frog)
    expect(tabShowingItem([toad], plugin, "")).toBeUndefined()
  })

  const canvas: WorkspaceItem = { kind: "canvas", path: "project/proj/document/board.canvas", projectSlug: "proj" }
  const first = tabWith(canvas)
  const second = tabWith(canvas)

  it("finds a tab showing the file, the active one first", () => {
    expect(tabShowingItem([nextTab(), first, second], canvas, "")).toBe(first)
    expect(tabShowingItem([first, second], canvas, second.id)).toBe(second)
  })

  it("ignores other files and non-file items that share a path", () => {
    expect(tabShowingItem([first], { ...canvas, path: "project/proj/document/other.canvas" }, "")).toBeUndefined()
    const diff: WorkspaceItem = { kind: "diff", path: "/repo", projectSlug: null }
    expect(tabShowingItem([tabWith(diff)], diff, "")).toBeUndefined()
  })

  it("finds the tab showing a Pi thread, the active one first", () => {
    const [a, b, other] = [piTab(threadPiItem("t1")), piTab(threadPiItem("t1")), piTab(threadPiItem("t2"))]
    expect(tabShowingItem([other, a, b], threadPiItem("t1"), "")).toBe(a)
    expect(tabShowingItem([other, a, b], threadPiItem("t1"), b.id)).toBe(b)
    expect(tabShowingItem([other], threadPiItem("t1"), "")).toBeUndefined()
  })

  it("finds the tab still showing a legacy Pi session, never mistaking its id for a thread's", () => {
    const legacy = piTab(legacyPiItem("s1"))
    expect(tabShowingItem([legacy], legacyPiItem("s1"), "")).toBe(legacy)
    expect(tabShowingItem([legacy], threadPiItem("s1"), "")).toBeUndefined()
  })

  it("never matches a Pi tab without a thread", () => {
    expect(tabShowingItem([piTab(threadPiItem(null))], threadPiItem(null), "")).toBeUndefined()
  })
})

describe("piThreadOf", () => {
  it("reads the thread of Pi tabs only", () => {
    expect(piThreadOf(piTab(threadPiItem("t1")))).toBe("t1")
    expect(piThreadOf(piTab(legacyPiItem("s1")))).toBeNull()
    expect(piThreadOf(nextTab())).toBeNull()
  })
})

describe("parseSavedTabs", () => {
  it("restores tabs with current config defaults and falls back to the first tab", () => {
    const tab = nextTab()
    const saved = parseSavedTabs(JSON.stringify({ tabs: [{ ...tab, config: undefined }], activeId: "gone" }))
    expect(saved).toEqual({ tabs: [tab], activeId: tab.id })
  })

  it.each([
    ["an unsaved chat, the tab's", null, "file", "file"],
    ["a saved chat, its file's", "chats/talk.json", "file", "chats"],
    ["a loose saved chat, none", "talk.json", "file", null],
  ])("gives a tab saved before chats had their own project %s", (_case, historyFile, tabSlug, chatSlug) => {
    const covered = { ...tabWith({ kind: "document", path: "notes.md", projectSlug: tabSlug }), historyFile, itemHidden: true, chatProjectSlug: undefined }
    const [restored] = parseSavedTabs(JSON.stringify({ tabs: [covered], activeId: covered.id }))!.tabs
    expect(restored).toMatchObject({ projectSlug: chatSlug, chatProjectSlug: chatSlug })
  })

  it("renames the chat's project behind an open file", () => {
    const tab = { ...tabWith({ kind: "document", path: "project/other/document/notes.md", projectSlug: "other" }), chatProjectSlug: "old" }
    expect(relocatedTab(tab, "old", "new")).toMatchObject({ projectSlug: "other", chatProjectSlug: "new" })
  })

  it("rejects missing, empty and malformed saves", () => {
    for (const raw of [null, "", "{", "{}", JSON.stringify({ tabs: [] })]) expect(parseSavedTabs(raw)).toBeNull()
  })

  it("keeps saved Pi tabs and drops tabs of a kind this build does not know", () => {
    const pi = { ...nextTab(), ...showingItem({ kind: "pi", path: "app", projectSlug: null, pi: { sessionId: "s1", repo: "app" } }) }
    const omp = { ...nextTab(), appMode: "omp", workspaceItem: { kind: "omp", path: "/git/app", projectSlug: null, omp: { kind: "session", sessionId: "o1" } } }
    const learn = { ...nextTab(), workspaceItem: { kind: "learn", path: "", projectSlug: null, learn: { kind: "home" } } }
    const newer = { ...nextTab(), workspaceItem: { kind: "from-a-newer-build", path: "x", projectSlug: null } }
    expect(parseSavedTabs(JSON.stringify({ tabs: [omp, learn, newer, pi], activeId: learn.id }))).toEqual({ tabs: [pi], activeId: pi.id })
    expect(parseSavedTabs(JSON.stringify({ tabs: [omp], activeId: omp.id }))).toBeNull()
  })

  it("reads an old build's chat over an item as hidden and the unsaved canvas it had as the chat", () => {
    // An old build saved `appMode` and no `itemHidden`
    const saved = (tab: Tab, appMode: string) => ({ ...tab, itemHidden: undefined, appMode })
    const held = tabWith({ kind: "document", path: "notes.md", projectSlug: "proj" })
    const scratch = { ...nextTab(), projectSlug: "proj" }
    const { tabs } = parseSavedTabs(JSON.stringify({ tabs: [saved(held, "chat"), saved(scratch, "canvas")], activeId: held.id }))!
    expect(tabs[0]).toEqual({ ...held, itemHidden: true })
    expect(tabs[1]).toMatchObject({ workspaceItem: null, itemHidden: false })
    expect(tabs[1]).not.toHaveProperty("appMode")
    const later = { ...scratch, workspaceItem: { kind: "scratch", path: "", projectSlug: "proj" } }
    expect(parseSavedTabs(JSON.stringify({ tabs: [later], activeId: later.id }))!.tabs[0]).toMatchObject({ id: later.id, workspaceItem: null })
  })

})

describe("Pi tabs", () => {
  it("start without a session in the checkout's repo and show under code", () => {
    const item = newPiItem("/home/me/git/app/", "proj")
    expect(item).toEqual({ kind: "pi", path: "app", projectSlug: "proj", pi: { threadId: null, repo: "/home/me/git/app" } })
    const tab = { ...nextTab(), ...showingItem(item) }
    expect(shownItem(tab)?.kind).toBe("pi")
    expect(tabLocation(tab, () => undefined)).toEqual({ category: "code", file: "app" })
  })
})

describe("factory tabs", () => {
  it("locates a board by its repo's folder and a task as a task, a renamed tab by its name", () => {
    const board = { ...nextTab(), ...showingItem(factoryItem("/home/me/git/app")) }
    expect(shownItem(board)?.kind).toBe("factory")
    expect(tabLocation(board, () => undefined)).toEqual({ category: "factory", file: "app" })
    const task = { ...nextTab(), ...showingItem(factoryItem("/home/me/git/app", "0123456789abcdef0123456789abcdef")) }
    expect(tabLocation(task, () => undefined)).toEqual({ category: "factory", file: "task" })
  })
})

describe("a file shown as a view", () => {
  const view = (path: string, isFileView: boolean): Tab => ({ ...nextTab(), id: path, workspaceItem: { kind: "view", view: "file", path, projectSlug: null, viewName: "a.png", isFileView } })

  it("follows its file, and closes with it", () => {
    const tab = view("/plots/a.png", true)
    expect(renamedTab(tab, "/plots/a.png", "/plots/b.png").workspaceItem).toMatchObject({ path: "/plots/b.png", viewName: undefined })
    expect(tabsAfterRemoval([tab, nextTab()], "/plots", tab.id, nextTab).tabs).toHaveLength(1)
  })

  it("leaves a view alone whose path is no file", () => {
    const tab = view("/plots/a.png", false)
    expect(renamedTab(tab, "/plots/a.png", "/plots/b.png")).toBe(tab)
    expect(tabsAfterRemoval([tab, nextTab()], "/plots", tab.id, nextTab).tabs).toHaveLength(2)
  })
})

it("tells the tabs of one view apart by the project it was opened for", () => {
  const factoryOf = (viewRepo: string): WorkspaceItem => ({ kind: "view", view: "factory", path: "", projectSlug: null, viewRepo })
  const tab = tabWith(factoryOf("/git/a"))
  expect(tabShowingItem([tab], factoryOf("/git/a"), "")).toBe(tab)
  expect(tabShowingItem([tab], factoryOf("/git/b"), "")).toBeUndefined()
})
