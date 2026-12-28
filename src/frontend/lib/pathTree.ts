// Browses a flat list of file paths as a directory tree; a directory without files and with one subdirectory collapses into it.

import { baseName, dirName } from "@/lib/paths"

export interface PathTreeNode {
  path: string
  dirs: PathTreeNode[]
  /** Full paths of the files directly in this directory. */
  files: string[]
}

interface RawNode {
  path: string
  children: Map<string, RawNode>
  files: string[]
}

function joinSeg(base: string, seg: string): string {
  if (base === "") return seg === "" ? "/" : seg
  if (base === "/") return "/" + seg
  return base + "/" + seg
}

function compress(raw: RawNode): PathTreeNode {
  const dirs = [...raw.children.values()].map(compress)
  if (raw.files.length === 0 && dirs.length === 1) return dirs[0]
  return { path: raw.path, dirs, files: raw.files }
}

export function buildPathTree(paths: string[]): PathTreeNode {
  const root: RawNode = { path: "", children: new Map(), files: [] }
  for (const p of paths) {
    const dir = dirName(p)
    let node = root
    if (dir !== "") {
      let cur = ""
      for (const seg of dir.split("/")) {
        cur = joinSeg(cur, seg)
        let child = node.children.get(cur)
        if (!child) {
          child = { path: cur, children: new Map(), files: [] }
          node.children.set(cur, child)
        }
        node = child
      }
    }
    node.files.push(p)
  }
  return compress(root)
}

/** Label of `childPath` within `parentPath`, its base name when it does not lie below it. */
export function relativeName(parentPath: string, childPath: string): string {
  if (parentPath && childPath.startsWith(parentPath === "/" ? "/" : parentPath + "/")) {
    return childPath.slice(parentPath === "/" ? 1 : parentPath.length + 1)
  }
  return baseName(childPath)
}
