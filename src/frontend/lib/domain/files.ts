// Types of mounted folders, their file trees, worktrees and changes, and rules that read a file tree.
import type { components } from "@/lib/client/generated/openapi"
import { isInside, relativeIn } from "@/lib/paths"

type Schemas = components["schemas"]

export type RootFile = Schemas["RootFile"]

/** What a branch's diff starts from: its target branch, or the commit its task or workspace started on. */
export type DiffStart = "target" | "session"

/** A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. */
export type FileTreeNode = Schemas["FileTreeNode"]

export const mountOf = (node: FileTreeNode): string => node.mount ?? node.path

interface ListedFolder {
  path: string
  children?: FileTreeNode[] | null
}

/** Whether a tree node can hold others; a folder that was not listed yet has no `children`. */
export const isFolderNode = (node: FileTreeNode): boolean => node.type !== "file"

/** Whether the tree `nodes` holds the node at the path `names`. What lies in an unlisted folder counts as held. */
function isListed(nodes: FileTreeNode[] | null | undefined, names: string[], depth = 0): boolean {
  const node = nodes?.find((candidate) => candidate.name === names[depth])
  if (!node) return false
  return depth === names.length - 1 || (isFolderNode(node) && !node.children) || isListed(node.children, names, depth + 1)
}

/**
 * Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
 * A file the tree hides on purpose (ignored, build output) counts as new every time.
 */
export function isNewFileIn(folders: ListedFolder[], path: string): boolean {
  const holders = folders.filter((folder) => folder.children && path !== folder.path && isInside(path, folder.path))
  return holders.length > 0 && !holders.some((folder) => isListed(folder.children, relativeIn(folder.path, path).split("/").filter(Boolean)))
}

/** Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. */
export type DirectoryListing = Schemas["DirectoryListing"]

export type Worktree = Schemas["WorktreeEntry"]

/** A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. */
export type WorktreeList = Schemas["WorktreeListResponse"]

export type DiffStatus = Schemas["DiffFile"]["status"]

/** A branch's changes against its `DiffStart`. */
export type BranchChanges = Schemas["TaskDiff"]

/** The changed files of a working tree; a file's line counts are null without a text diff. */
export type RootDiffFiles = Schemas["DiffStatusResponse"]
