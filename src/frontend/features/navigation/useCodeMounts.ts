// The Code section's data: the file mounts' tree, worktrees, git status and archive state, and each workspace's Pi sessions
// (threads and importable session files, `usePiSidebar`), plus the checkouts holding sessions outside every mount.
// - Works with Sidebar (the section's rows), useWorktrees and the shared mount tree resource
"use client"

import { useEffect, useState } from "react"
import { Factory } from "lucide-react"
import { useHostAccess } from "@/contexts/SettingsContext"
import { useTabId, type WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { factoryItem } from "@/features/factory/items"
import { useFactoryRepos } from "@/features/factory/useFactoryRepos"
import { usePiRepositories, usePiSidebar } from "@/features/pi/usePiSidebar"
import { useResource } from "@/hooks/useResource"
import { addFileRoot, removeFileRoot } from "@/lib/backend/api"
import { fileRootsEnabledResource, refreshRootTree, revalidateMounts, revalidateOnActivation, rootTreeResource } from "@/lib/backend/resources"
import { mountOf, type FileTreeNode } from "@/lib/domain/files"
import { isInside, trimSlash } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useArchivedDirectories } from "./useArchivedDirectories"
import { useSidebar } from "./SidebarContext"
import { useGitStatus } from "./useGitStatus"
import { useWorktrees } from "./useWorktrees"

/** The tree before its first read. */
const NO_TREE: FileTreeNode[] = []

interface CodeMountsOptions {
  onItemOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
}

/** File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and worktrees. */
export function useCodeMounts({ onItemOpen }: CodeMountsOptions) {
  const hostAccess = useHostAccess()
  const tabId = useTabId()
  const { collapsed } = useSidebar()
  const { schedule } = useUndoDelete()
  const { archived, setArchived } = useArchivedDirectories()
  // The tree read for other worktrees replaces the shown one once it arrives, so picking a worktree never empties the section.
  const [shownTree, setShownTree] = useState<FileTreeNode[]>()
  const rootTreeData = shownTree ?? NO_TREE
  const mounts = rootTreeData.map(mountOf)
  const openFactoryRepo = useFactoryRepos(hostAccess)
  const sessions = usePiSidebar({
    onOpen: onItemOpen,
    workspaceActions: (directory, label, reportError) => !hostAccess ? [] : [{
      label: `Open factory for ${label}`,
      menuLabel: "Open factory",
      icon: Factory,
      inline: true,
      onClick: async () => {
        reportError("")
        try {
          onItemOpen?.(factoryItem(await openFactoryRepo(directory)))
        } catch (cause) {
          reportError(errorMessage(cause, "Could not open the factory"))
        }
      },
    }],
  })
  const repositories = usePiRepositories()
  const worktrees = useWorktrees(mounts)
  const rootTree = rootTreeResource(worktrees.activeWorktrees.join("\n"))
  const loadedTree = useResource("Sidebar file mounts", rootTree)
  if (loadedTree !== undefined && loadedTree !== shownTree) setShownTree(loadedTree)

  // Nothing announces changes on disk or to a worktree's status: a tab coming to the front reads them again for every tab.
  // The tree and worktrees only while the sidebar shows them: opening it, or showing other worktrees, reads them again.
  useEffect(() => {
    revalidateOnActivation()
  }, [tabId])
  useEffect(() => {
    if (!collapsed) revalidateMounts()
  }, [tabId, collapsed, rootTree])

  /** Run `add`, then read the tree again; the file picker's availability may change with it. */
  const mountThen = async (add: () => Promise<unknown>) => {
    await add()
    await refreshRootTree()
    fileRootsEnabledResource.invalidate()
  }

  const removeMount = (mount: string, name: string) => schedule(`root:${mount}`, name, () => mountThen(() => removeFileRoot(mount)))

  const gitOf = useGitStatus(rootTreeData.map((node) => node.path), !collapsed)

  const unmounted = sessions.unmountedWorkspaces(mounts)
  // Neither mounted nor holding a session: reachable only by mounting
  const unused = repositories.filter((repository) => !mounts.some((mount) => isInside(repository.path, mount)) && !unmounted.some((workspace) => workspace.path === trimSlash(repository.path)))
  const mountRepository = (path: string) => mountThen(() => addFileRoot(path))

  return {
    hostAccess, sessions, rootTreeData, mounts, unmounted, unused, mountRepository, folder: worktrees.folder,
    archived, setArchived, mountThen, removeMount, gitOf,
  }
}
