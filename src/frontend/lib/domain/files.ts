// File-root wire types (aliases of the backend's schema) and the tree helpers that read them.
// - Narrowed: a changed file's line counts, optional in the schema, always sent (null without a text diff)
import type { components } from "@/lib/client/generated/openapi"
import { isInside, relativeIn } from "@/lib/paths"

type Schemas = components["schemas"]

export type RootFile = Schemas["RootFile"]

/** What a branch's diff starts from: its target branch, or the commit its task or workspace started on. */
export type DiffStart = "target" | "session"

/** A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. */
export type FileTreeNode = Schemas["FileTreeNode"]

/** Registered path of a file-root node: its mount when set, else its own path. */
export const mountOf = (node: FileTreeNode): string => node.mount ?? node.path

/** A folder with its listed tree, a mount root or a project's folder entry. */
interface ListedFolder {
  path: string
  children?: FileTreeNode[] | null
}

/** Whether a tree node can hold others; a folder that was not listed yet has no `children`. */
export const isFolderNode = (node: FileTreeNode): boolean => node.type !== "file"

/** Whether the listed `nodes` hold the node reached by `names` from them, walking one segment per level. What lies in an unlisted folder counts as held. */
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

/** A branch's changes against where it branched off its target (a factory task's, a thread workspace's). */
export type BranchChanges = Schemas["TaskDiff"]

/** A changed file; its counts are null without a text diff (the backend always sends them, the schema marks them optional). */
type ChangedFile = Schemas["DiffFile"] & { added: number | null; removed: number | null }

export type RootDiffFiles = Omit<Schemas["DiffStatusResponse"], "files"> & { files: ChangedFile[] }
