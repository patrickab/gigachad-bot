// The Code section's data: the file mounts' tree, worktrees, git status and archive state, and each workspace's Pi sessions
// (threads, `usePiSidebar`), plus the checkouts holding sessions outside every mount.
// - Works with SidebarBody (the section's rows), useWorktrees and the shared mount tree resource
// - `useCodeMounts` runs only while the sidebar shows; `useActivationReads`, for the always mounted Sidebar, also while it is collapsed
"use client"

import { useEffect, useState } from "react"
import { Factory } from "lucide-react"
import { useHostAccess } from "@/contexts/SettingsContext"
import { useTabId, type WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { factoryItem } from "@/features/factory/items"
import { useFactoryRepos } from "@/features/factory/useFactoryRepos"
import { usePiSidebar } from "@/features/pi/usePiSidebar"
import { usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useResource } from "@/hooks/useResource"
import {
  addFileRoot, removeFileRoot, fileRootsEnabledResource, refreshRootTree, revalidateMounts,
  revalidateOnActivation, rootTreeResource,
} from "@/lib/client"
import { mountOf, type FileTreeNode } from "@/lib/domain/files"
import { isInside, trimSlash } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useArchivedDirectories } from "./useArchivedDirectories"
import { useGitStatus } from "./useGitStatus"
import { useWorktrees } from "./useWorktrees"

/** The tree before its first read. */
const NO_TREE: FileTreeNode[] = []

/** Read again what changes without an event, and every failed read of the data layer, whenever another tab comes to the front. */
export function useActivationReads(tabId: string) {
  useEffect(() => {
    revalidateOnActivation()
  }, [tabId])
}

/** Run `add`, then read the tree again; the file picker's availability may change with it. */
export async function mountThen(add: () => Promise<unknown>) {
  await add()
  await refreshRootTree()
  fileRootsEnabledResource.invalidate()
}

interface CodeMountsOptions {
  onItemOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
}

/** File mounts of the Code section: their tree, worktrees, Pi sessions and archive state. Every tab shares the tree and worktrees. */
export function useCodeMounts({ onItemOpen }: CodeMountsOptions) {
  const hostAccess = useHostAccess()
  const tabId = useTabId()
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

  // Nothing announces changes on disk or to a worktree's status: a tab coming to the front, opening the sidebar and showing
  // other worktrees read them again.
  useEffect(() => {
    revalidateMounts()
  }, [tabId, rootTree])

  const removeMount = (mount: string, name: string) => schedule(`root:${mount}`, name, () => mountThen(() => removeFileRoot(mount)))

  const gitOf = useGitStatus(rootTreeData.map((node) => node.path), true)

  const unmounted = sessions.unmountedWorkspaces(mounts)
  // Neither mounted nor holding a session: reachable only by mounting
  const unused = repositories.filter((repository) => !mounts.some((mount) => isInside(repository.path, mount)) && !unmounted.some((workspace) => workspace.path === trimSlash(repository.path)))
  const mountRepository = (path: string) => mountThen(() => addFileRoot(path))

  return {
    hostAccess, sessions, rootTreeData, mounts, unmounted, unused, mountRepository, folder: worktrees.folder,
    archived, setArchived, removeMount, gitOf,
  }
}
