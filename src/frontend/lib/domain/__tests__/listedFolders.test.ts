import { describe, expect, it } from "vitest"
import { isNewFileIn, type FileTreeNode } from "../files"

const file = (path: string): FileTreeNode => ({ path, name: path.split("/").at(-1)!, type: "file" })
const mount = (children: FileTreeNode[]) => [{ path: "/repo", name: "repo", type: "root", children }]

describe("isNewFileIn", () => {
  it("tells a new file only where the folder's entries were listed", () => {
    const tree = mount([{ path: "/repo/open", name: "open", type: "folder", children: [file("/repo/open/a.md")] }, { path: "/repo/closed", name: "closed", type: "folder" }])
    expect(isNewFileIn(tree, "/repo/open/a.md")).toBe(false)
    expect(isNewFileIn(tree, "/repo/open/b.md")).toBe(true)
    expect(isNewFileIn(tree, "/repo/closed/b.md")).toBe(false)
    expect(isNewFileIn(tree, "/repo/unknown/b.md")).toBe(true)
  })
})
