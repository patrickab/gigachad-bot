import { describe, expect, it, vi } from "vitest"
import type { FileTreeNode } from "@/lib/domain/files"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), fileRootTree: vi.fn(), loadFileViewerText: vi.fn() }))
vi.mock("@/lib/backend/api", () => api)

import { docsFiles, loadContexts } from "../agentContext"

const REPO = "/git/repo"
const file = (path: string): FileTreeNode => ({ name: path.split("/").at(-1)!, path, type: "file" })
const folder = (path: string, children: FileTreeNode[]): FileTreeNode => ({ name: path.split("/").at(-1)!, path, type: "folder", children })
const repoRoot = (path: string, mount?: string): FileTreeNode => ({
  name: "repo", path, mount, type: "root",
  children: [
    folder(`${path}/.docs`, [
      file(`${path}/.docs/ui.md`),
      folder(`${path}/.docs/map`, [folder(`${path}/.docs/map/factory`, [file(`${path}/.docs/map/factory/contexts.md`)])]),
      folder(`${path}/.docs/adr`, [file(`${path}/.docs/adr/a.txt`)]),
    ]),
    file(`${path}/README.md`),
  ],
})
const OTHER: FileTreeNode = { name: "other", path: "/git/other", type: "root", children: [folder("/git/other/.docs", [file("/git/other/.docs/x.md")])] }

describe("docsFiles", () => {
  it.each([
    ["the repo's root", [OTHER, repoRoot(REPO)], [`${REPO}/.docs/ui.md`, `${REPO}/.docs/map/factory/contexts.md`]],
    ["a worktree of the repo", [repoRoot("/wt/a", REPO)], ["/wt/a/.docs/ui.md", "/wt/a/.docs/map/factory/contexts.md"]],
    ["a root without .docs", [{ name: "repo", path: REPO, type: "root", children: [file(`${REPO}/README.md`)] } as FileTreeNode], []],
  ])("lists the .md files under .docs for %s", (_, tree, expected) => {
    expect(docsFiles(tree, REPO)).toEqual(expected)
  })

  it("throws when no root is the repo", () => {
    expect(() => docsFiles([OTHER], REPO)).toThrow(`${REPO} is not a mounted folder`)
  })
})

describe("loadContexts", () => {
  it("returns an agent's launches from contexts.get", async () => {
    const launches = [{ role: "coder", at: "1", parts: [], cacheShare: null }, { role: "coder", at: "2", parts: [], cacheShare: 0.5 }]
    api.callFactory.mockResolvedValue({ agent: "coder:t1", contexts: launches })
    expect(await loadContexts({ kind: "agent", handle: "coder:t1" })).toEqual(launches)
    expect(api.callFactory).toHaveBeenCalledWith("contexts.get", { agent: "coder:t1" })
  })

  it("builds the docs as one context of stable parts", async () => {
    const root: FileTreeNode = { name: "repo", path: REPO, type: "root", children: [folder(`${REPO}/.docs`, [file(`${REPO}/.docs/a.md`), file(`${REPO}/.docs/b.md`)])] }
    api.fileRootTree.mockResolvedValue({ enabled: true, tree: [root] })
    api.loadFileViewerText.mockImplementation(async (path: string) => (path.endsWith("a.md") ? "0123456789" : "abcdefg"))
    const [context] = await loadContexts({ kind: "docs", repo: REPO })
    expect(context).toMatchObject({ role: "docs", cacheShare: null })
    expect(context.parts.map(({ name, stable, chars, tokens }) => ({ name, stable, chars, tokens }))).toEqual([
      { name: ".docs/a.md", stable: true, chars: 10, tokens: 3 },
      { name: ".docs/b.md", stable: true, chars: 7, tokens: 2 },
    ])
  })
})
