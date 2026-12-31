// The sidebar's data about code folders: the mounted ones with their files, worktrees, git state and agent sessions, and the
// checkouts that are not mounted.
"use client"

import { useEffect, useRef, useState } from "react"
import { SquareKanban } from "lucide-react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { sidebarToolKinds } from "@/components/ui/snap-view/defineSnapView"
import { toggleMode, useShownModeKind, useModeRepo } from "@/components/ui/snap-view/sidebarTools"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { factoryItem } from "@/features/factory/items"
import { useFactoryRepos } from "@/features/factory/useFactoryRepos"
import { usePiSidebar, type ReadFront } from "@/features/pi/usePiSidebar"
import { usePiRepositories } from "@/features/threads/sessionCheckouts"
import { usePageVisible } from "@/hooks/usePolling"
import { useResource } from "@/hooks/useResource"
import {
  addFileRoot, removeFileRoot, fileRootsEnabledResource, refreshRootTree, revalidateCheckout, revalidateMounts,
  revalidateOnActivation, rootTreeKey, rootTreeResource, watchCheckouts,
} from "@/lib/client"
import { mountOf, type FileTreeNode } from "@/lib/domain/files"
import type { ProjectListItem } from "@/lib/domain/projects"
import { isInside, trimSlash } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useArchivedDirectories } from "./useArchivedDirectories"
import { useGitStatus } from "./useGitStatus"
import { useWorktrees } from "./useWorktrees"
import { isMountOpen } from "./workspaceTree"

const NO_TREE: FileTreeNode[] = []

/** Read again what changes without an event, and every failed read, whenever another tab comes to the front. */
export function useActivationReads(tabId: string) {
  useEffect(() => {
    revalidateOnActivation()
  }, [tabId])
}

/**
 * Read the mounts again whenever another tab comes to the front: nothing announces changes in one without git, of ignored files
 * or to a worktree that is not shown.
 */
export function useMountActivationReads(tabId: string) {
  useEffect(() => {
    revalidateMounts()
  }, [tabId])
}

/** Run `change`, which adds or removes a mount, then read again what depends on the mounts. */
export async function changeMounts(change: () => Promise<unknown>) {
  await change()
  await refreshRootTree()
  fileRootsEnabledResource.invalidate()
}

interface CodeMountsOptions {
  hostAccess: boolean
  /** Paths of the open folders, the only ones whose entries are read. */
  expandedFolders: ReadonlySet<string>
  isExpanded: (id: string) => boolean
  projects: ProjectListItem[]
  readFront: ReadFront
  onItemOpen: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** False shows every mount as its main checkout, since no list picks a worktree. */
  showsSessions: boolean
}

const NO_WORKTREES: string[] = []

/** Never renders on a tab switch: `useMountActivationReads` beside it does the reads of one. */
export function useCodeMounts({ hostAccess, expandedFolders, isExpanded, projects, readFront, onItemOpen, showsSessions }: CodeMountsOptions) {
  const { schedule, pending } = useUndoDelete()
  const { archived, setArchived } = useArchivedDirectories()
  // The tree of other worktrees or open folders replaces the shown one only once it arrives, so the section never empties
  const [shownTree, setShownTree] = useState<FileTreeNode[]>()
  const rootTreeData = shownTree ?? NO_TREE
  const mounts = rootTreeData.map(mountOf)
  const openFactoryRepo = useFactoryRepos(hostAccess)
  const sessions = usePiSidebar({
    readFront,
    onOpen: onItemOpen,
    workspaceActions: (directory, label, reportError) => !hostAccess ? [] : [{
      label: `Open task board for ${label}`,
      menuLabel: "Open task board",
      icon: SquareKanban,
      onClick: async () => {
        reportError("")
        try {
          onItemOpen(factoryItem(await openFactoryRepo(directory)))
        } catch (cause) {
          reportError(errorMessage(cause, "Could not open the factory"))
        }
      },
    }],
  })
  const repositories = usePiRepositories()
  const worktrees = useWorktrees(mounts, (mount) => showsSessions && isMountOpen(mount, { projects, archived, pending, isExpanded }))
  const activeWorktrees = showsSessions ? worktrees.activeWorktrees : NO_WORKTREES
  const shownWorktrees = activeWorktrees.join("\n")
  const rootTree = rootTreeResource(rootTreeKey({ worktrees: activeWorktrees, expanded: [...expandedFolders] }))
  const loadedTree = useResource("Sidebar file mounts", rootTree)
  if (loadedTree !== undefined && loadedTree !== shownTree) setShownTree(loadedTree)

  // Forget the tree of the folders open before: going back to them must read the disk again
  const readTree = useRef(rootTree)
  useEffect(() => {
    if (readTree.current === rootTree) return
    readTree.current.invalidate()
    readTree.current = rootTree
  }, [rootTree])

  useEffect(() => {
    revalidateMounts()
  }, [shownWorktrees])

  const shownRoots = rootTreeData.map((node) => node.path)
  const mountByRootKey = JSON.stringify(rootTreeData.map((node) => [node.path, mountOf(node)]))
  const isPageVisible = usePageVisible()
  useEffect(() => {
    const mountByRoot = new Map(JSON.parse(mountByRootKey) as [string, string][])
    if (!isPageVisible || mountByRoot.size === 0) return
    return watchCheckouts([...mountByRoot.keys()], (root) => revalidateCheckout(mountByRoot.get(root) ?? root, root))
  }, [isPageVisible, mountByRootKey])

  const removeMount = (mount: string, name: string) => schedule(`root:${mount}`, name, () => changeMounts(() => removeFileRoot(mount)))

  const gitOf = useGitStatus(shownRoots)

  const unmounted = sessions.unmountedWorkspaces(mounts)
  const unused = repositories.filter(({ path }) => {
    const isMounted = mounts.some((mount) => isInside(path, mount))
    const holdsSession = unmounted.some((workspace) => workspace.path === trimSlash(path))
    return !isMounted && !holdsSession
  })
  const mountRepository = (path: string) => changeMounts(() => addFileRoot(path))

  const shownMode = useShownModeKind()
  const modeRepo = useModeRepo(shownMode ?? "")
  /** The project's own modes, e.g. its factory, as buttons of its strip. */
  const modeButtons = (mount: string): FileTreeItem<string>[] => !hostAccess ? [] : sidebarToolKinds()
    .filter(({ sidebarTool }) => sidebarTool?.scope === "project")
    .map((tool) => ({
      id: `mode:${tool.kind}:${mount}`, label: tool.noun, icon: tool.icon, type: "element",
      isActive: shownMode === tool.kind && modeRepo === mount,
      onSelect: () => toggleMode(tool, { repo: mount, isOfRepo: true }),
    }))

  return {
    modeButtons, sessions, rootTreeData, mounts, unmounted, unused, mountRepository, folder: worktrees.folder,
    archived, setArchived, removeMount, gitOf,
  }
}
