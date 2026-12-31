// Gives the desktop app the list of saved chats, how they branch off each other, and the actions that change them.
"use client"

import { createContext, useCallback, useMemo, type ReactNode } from "react"
import {
  createBranch as apiCreateBranch, mergeBranch as apiMergeBranch, cascadeDelete as apiCascadeDelete,
  moveHistoryItem as apiMoveHistoryItem, historiesResource, refresh,
} from "@/lib/client"
import type { BranchMeta } from "@/lib/domain/histories"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useResourceState } from "@/hooks/useResource"

type PathByChatId = ReadonlyMap<string, string>

interface BranchActions {
  onFileClick: (file: string, qaIndex?: number) => void
  refreshAll: () => Promise<void>
  createBranch: (parentFile: string, branchMessageIdx: number) => Promise<{ childFile: string; chatId: string }>
  mergeBranch: (childFile: string) => Promise<void>
  cascadeDelete: (filename: string) => Promise<string[]>
}

interface BranchContextValue extends BranchActions {
  branchMeta: Record<string, BranchMeta>
  pathByChatId: PathByChatId
  visibleRootFiles: string[]
  historiesLoading: boolean
  moveHistory: (filename: string, targetDir: string) => Promise<void>
}

const BranchContext = createContext<BranchContextValue | null>(null)
/** Its value never changes with the histories, so their refresh re-renders none of its consumers. */
const BranchActionsContext = createContext<BranchActions | null>(null)

const NO_META: Record<string, BranchMeta> = {}
const NO_FILES: string[] = []

const refreshAll = () => refresh(historiesResource)

export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (newPathByOldPath: ReadonlyMap<string, string>) => void
  children: ReactNode
}) {
  const { value: histories, error } = useResourceState("Chat histories", historiesResource)
  const branchMeta = histories?.branchMeta ?? NO_META
  const rootFiles = histories?.files ?? NO_FILES
  const historiesLoading = histories === undefined && error === null

  const pathByChatId = useMemo(() => indexByChatId(branchMeta), [branchMeta])

  const visibleRootFiles = useMemo(
    () => rootFiles.filter((f) => !branchMeta[f]?.parent_id),
    [rootFiles, branchMeta],
  )
  const moveHistory = useCallback(async (filename: string, targetDir: string) => {
    const moved = await apiMoveHistoryItem(filename, targetDir)
    // An older backend that still runs answers the moved chat alone
    const newPaths = moved.new_paths ?? { [filename]: moved.new_path }
    // Before the lists are read: until then an open chat saves to its old path
    onHistoriesMoved?.(new Map(Object.entries(newPaths)))
    await refreshAll()
  }, [onHistoriesMoved])

  const doCreateBranch = useCallback(async (parentFile: string, branchMessageIdx: number) => {
    const result = await apiCreateBranch(parentFile, branchMessageIdx)
    await refreshAll()
    return { childFile: result.child_file, chatId: result.chat_id }
  }, [])

  const doMergeBranch = useCallback(async (childFile: string) => {
    await apiMergeBranch(childFile)
    await refreshAll()
  }, [])

  const doCascadeDelete = useCallback(async (filename: string) => {
    const result = await apiCascadeDelete(filename)
    await refreshAll()
    return result.deleted
  }, [])

  const actions = useMemo<BranchActions>(() => ({
    onFileClick,
    refreshAll,
    createBranch: doCreateBranch,
    mergeBranch: doMergeBranch,
    cascadeDelete: doCascadeDelete,
  }), [onFileClick, doCreateBranch, doMergeBranch, doCascadeDelete])
  const value = useMemo<BranchContextValue>(() => ({
    ...actions, branchMeta, pathByChatId, visibleRootFiles, historiesLoading, moveHistory,
  }), [actions, branchMeta, pathByChatId, visibleRootFiles, historiesLoading, moveHistory])

  return (
    <BranchActionsContext.Provider value={actions}>
      <BranchContext.Provider value={value}>
        {children}
      </BranchContext.Provider>
    </BranchActionsContext.Provider>
  )
}

export function useBranches() {
  return useRequiredContext(BranchContext, "useBranches must be inside BranchProvider")
}

export function useBranchActions() {
  return useRequiredContext(BranchActionsContext, "useBranchActions must be inside BranchProvider")
}

function indexByChatId(branchMeta: Record<string, BranchMeta>): PathByChatId {
  const pathByChatId = new Map<string, string>()
  for (const [path, { chat_id }] of Object.entries(branchMeta)) {
    if (chat_id) pathByChatId.set(chat_id, path)
  }
  return pathByChatId
}

/** The chat that `file` was branched off first, through any number of branches; `file` itself when it is no branch. */
export function rootChatOf(file: string, meta: Record<string, BranchMeta>, pathByChatId: PathByChatId): string {
  const visited = new Set<string>()
  let current = file
  while (!visited.has(current)) {
    visited.add(current)
    const parentId = meta[current]?.parent_id
    current = (parentId && pathByChatId.get(parentId)) || current
  }
  return current
}

/** Whether the chat `descendant` was branched off `ancestor`, directly or through other branches. False for the chat itself. */
export function isAncestorOf(ancestor: string, descendant: string, meta: Record<string, BranchMeta>, pathByChatId: PathByChatId): boolean {
  const ancestorChatId = meta[ancestor]?.chat_id
  if (!ancestorChatId) return false
  let current: string | null = descendant
  const visited = new Set<string>()
  while (current && !visited.has(current)) {
    visited.add(current)
    const parentId: string | null | undefined = meta[current]?.parent_id
    if (parentId === ancestorChatId) return true
    if (!parentId) break
    current = pathByChatId.get(parentId) ?? null
  }
  return false
}