// The "Worktrees" folder of each mounted git clone: lists, switches, creates and removes its worktrees.
"use client"

import { useState } from "react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { ErrorText } from "@/components/ui/ErrorText"
import { WorktreesIcon } from "@/components/ui/WorktreesIcon"
import { useQuietResourceFamilyState } from "@/hooks/useResource"
import { useStoredJson } from "@/hooks/useStoredJson"
import {
  ApiError, createWorktree, deleteWorktreeBranch, openDefaultWorktree, removeWorktree, revalidateMounts,
  worktreesKey, worktreesResource,
} from "@/lib/client"
import type { Worktree, WorktreeList } from "@/lib/domain/files"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

const ACTIVE_STORAGE_KEY = "active_worktrees"

function DismissibleError({ message, onDismiss }: { message: string; onDismiss: () => void }) {
  return <p role="alert" className="flex items-center gap-1 py-0.5 text-[11px] text-danger">
    <span className="min-w-0 flex-1">{message}</span>
    <button onClick={onDismiss} className="rounded px-1 text-ink-muted hover:bg-hover hover:text-ink">Dismiss</button>
  </p>
}

/** The stored selection, the worktree by its mount, without entries of another shape. */
function parseActive(raw: unknown): Record<string, string> {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return {}
  return Object.fromEntries(Object.entries(raw).filter((entry): entry is [string, string] => typeof entry[1] === "string"))
}

/** Questions after the trash click: force a dirty worktree, offer deleting its branch, force an unmerged branch. */
type RemovalStep = "force" | "branch" | "unmerged"

interface Removal {
  mount: string
  worktree: Worktree
  /** The worktrees listed before it when its removal began, which mark its place once a list lacks it. */
  precedingPaths: string[]
  /** null while git works. */
  step: RemovalStep | null
  error: string
}

const QUESTIONS: Record<RemovalStep, (branch: string) => string> = {
  force: () => "Uncommitted changes are lost. Force remove?",
  branch: (branch) => `Delete branch ${branch}?`,
  unmerged: () => "Branch has unmerged commits. Delete anyway?",
}

// Never empty, as `describeError` can be: a removal without an error text reads as still running
const errorText = (error: unknown) => errorMessage(error, String(error))
const isConflict = (error: unknown) => error instanceof ApiError && error.status === 409

const holds = (worktrees: Worktree[], path: string) => worktrees.some((worktree) => worktree.path === path)

/** `worktrees` with the one of `removal` at its place, which a list read during the removal may lack. */
function keepRemoved(worktrees: Worktree[], { worktree, precedingPaths }: Removal): Worktree[] {
  if (holds(worktrees, worktree.path)) return worktrees
  const index = worktrees.findLastIndex(({ path }) => precedingPaths.includes(path)) + 1
  return [...worktrees.slice(0, index), worktree, ...worktrees.slice(index)]
}

/** `3 changed ↑2 ↓1`: uncommitted files, then commits ahead of and behind the base branch. */
function worktreeStatus(worktree: Worktree): string | undefined {
  const parts = [
    worktree.changed_files ? `${worktree.changed_files} changed` : "",
    worktree.ahead ? `↑${worktree.ahead}` : "",
    worktree.behind ? `↓${worktree.behind}` : "",
  ].filter(Boolean)
  return parts.length ? parts.join(" ") : undefined
}

/**
 * The selected worktrees and the sidebar's "Worktrees" folder of each of the `mounts`.
 *
 * - Every list is read once. From then on only the lists of mounts whose folder `isShown` are read again
 * - A list outdated meanwhile shows at once with its folder, until the new one arrives
 */
export function useWorktrees(mounts: string[], isShown: (mount: string) => boolean) {
  const [active, updateActive] = useStoredJson(ACTIVE_STORAGE_KEY, parseActive)
  const keyOf = (mount: string) => worktreesKey(mount, active[mount])
  // The list of another checkout replaces the shown one only once it arrives, so picking a worktree never empties the folder
  const [shownLists, setShownLists] = useState<Record<string, WorktreeList | undefined>>({})
  // All together until each has a list: a mount leaving the set would abort the first reads of the others
  const isEveryListRead = mounts.every((mount) => shownLists[mount])
  // A resource nobody subscribes to is not read again after a change, only forgotten; its list stays in `shownLists`
  const followedMounts = isEveryListRead ? mounts.filter(isShown) : mounts
  const { values: loaded, errors } = useQuietResourceFamilyState(worktreesResource, followedMounts.map(keyOf))
  const lists = Object.fromEntries(mounts.map((mount) => [mount, loaded[keyOf(mount)] ?? shownLists[mount]]))
  if (mounts.some((mount) => lists[mount] !== shownLists[mount])) setShownLists(lists)
  const [removal, setRemoval] = useState<Removal | null>(null)
  // Until a list lacks it: its folder no longer exists, though the shown list may still hold it
  const [removedWorktree, setRemovedWorktree] = useState<{ mount: string; path: string } | null>(null)
  const listAfterRemoval = removedWorktree && lists[removedWorktree.mount]
  if (listAfterRemoval && !holds(listAfterRemoval.worktrees, removedWorktree.path)) setRemovedWorktree(null)
  const [defaultError, setDefaultError] = useState<{ mount: string; error: string } | null>(null)

  const setActive = (mount: string, path: string | null) => updateActive((latest) => {
    const next = { ...latest }
    if (path) next[mount] = path
    else delete next[mount]
    return next
  })

  /** The stored worktree while it still exists, else the clone. */
  const shown = (mount: string): Worktree | undefined => {
    const worktrees = lists[mount]?.worktrees ?? []
    return worktrees.find((worktree) => worktree.path === active[mount]) ?? worktrees.find((worktree) => worktree.is_main)
  }

  /** Select a checkout that may be new to the shown list, once a list holding it is read. */
  const readThenSelect = async (mount: string, path: string) => {
    const checkout = path === mount ? null : path
    // The folder shows the failure once the checkout is selected
    await worktreesResource(worktreesKey(mount, checkout ?? undefined)).load().catch(() => {})
    setActive(mount, checkout)
  }

  const selectDefault = async (mount: string) => {
    setDefaultError(null)
    try {
      const checkout = await openDefaultWorktree(mount)
      await readThenSelect(mount, checkout.path)
    } catch (error) {
      setDefaultError({ mount, error: errorText(error) })
    }
  }

  const finish = () => {
    setRemoval(null)
    revalidateMounts()
  }

  const removed = (current: Removal) => {
    const { mount, worktree } = current
    setRemovedWorktree({ mount, path: worktree.path })
    if (active[mount] === worktree.path) setActive(mount, null)
    if (!worktree.branch) return finish()
    setRemoval({ ...current, step: "branch", error: "" })
    revalidateMounts()
  }

  const startRemoval = async (mount: string, worktree: Worktree, listed: Worktree[]) => {
    const precedingPaths = listed.slice(0, listed.indexOf(worktree)).map(({ path }) => path)
    const current: Removal = { mount, worktree, precedingPaths, step: null, error: "" }
    setRemoval(current)
    try {
      await removeWorktree(mount, worktree.path)
      removed(current)
    } catch (error) {
      setRemoval(isConflict(error) ? { ...current, step: "force" } : { ...current, error: errorText(error) })
    }
  }

  const answer = async (current: Removal, yes: boolean) => {
    if (!yes || !current.step) return finish()
    setRemoval({ ...current, step: null, error: "" })
    try {
      if (current.step === "force") {
        await removeWorktree(current.mount, current.worktree.path, true)
        return removed(current)
      }
      await deleteWorktreeBranch(current.mount, current.worktree.branch ?? "", current.step === "unmerged")
      finish()
    } catch (error) {
      setRemoval(current.step === "branch" && isConflict(error) ? { ...current, step: "unmerged" } : { ...current, error: errorText(error) })
    }
  }

  const removalDetail = (current: Removal) => <>
    {current.step && <InlineConfirm
      question={QUESTIONS[current.step](current.worktree.branch ?? "")}
      onYes={() => void answer(current, true)} onNo={() => void answer(current, false)}
    />}
    {!current.step && !current.error && <p className="py-0.5 text-[11px] text-ink-faint">Removing…</p>}
    {current.error && <DismissibleError message={current.error} onDismiss={finish} />}
  </>

  /** The folder of `mount`, null for one that is no git clone and until its worktrees are read. */
  const folder = (mount: string): FileTreeItem<string> | null => {
    const list = lists[mount]
    const key = keyOf(mount)
    const readError = loaded[key] ? undefined : errors[key]
    const row = {
      id: `worktrees:${mount}`, label: "Worktrees", icon: WorktreesIcon, type: "folder" as const,
      detail: readError && <ErrorText className="py-0.5 text-[11px]">Could not read the worktrees: {readError}</ErrorText>,
    }
    if (!list) return readError ? row : null
    if (!list.is_clone) return null
    const current = shown(mount)
    const base = list.default_base
    const defaultBranch = list.default_branch
    const mountRemoval = removal?.mount === mount ? removal : null
    const worktrees = mountRemoval ? keepRemoved(list.worktrees, mountRemoval) : list.worktrees
    const defaultCheckout = worktrees.find((worktree) => worktree.branch === defaultBranch)
    const isInRemoval = (worktree: Worktree) => worktree.path === mountRemoval?.worktree.path
    const isRemoved = (worktree: Worktree) => worktree.path === removedWorktree?.path || !list.worktrees.includes(worktree)
    // The worktrees of agents are left out: there are so many that they would bury the user's own
    const listed = worktrees.filter((worktree) =>
      worktree.is_main || worktree === defaultCheckout || worktree.path === current?.path || mounts.includes(worktree.path) || isInRemoval(worktree))
    const children: FileTreeItem<string>[] = listed
      .sort((left, right) => Number(right === defaultCheckout) - Number(left === defaultCheckout) || Number(right.is_main) - Number(left.is_main))
      .map((worktree) => ({
        id: `worktree:${worktree.path}`, label: worktree.branch ?? baseName(worktree.path), type: "element",
        badge: worktreeStatus(worktree),
        isActive: worktree.path === current?.path,
        onSelect: isRemoved(worktree) ? undefined : () => setActive(mount, worktree.is_main ? null : worktree.path),
        onDelete: worktree.is_main || removal || isRemoved(worktree) ? undefined : () => void startRemoval(mount, worktree, worktrees),
        detail: mountRemoval && isInRemoval(worktree) ? removalDetail(mountRemoval) : undefined,
      }))
    if (defaultBranch && !defaultCheckout) children.unshift({
      id: `default-worktree:${mount}`, label: defaultBranch, type: "element",
      onSelect: () => void selectDefault(mount),
      detail: defaultError?.mount === mount ? <DismissibleError message={defaultError.error} onDismiss={() => setDefaultError(null)} /> : undefined,
    })
    return {
      ...row,
      meta: current && <span aria-label={`Selected checkout: ${current.branch ?? baseName(current.path)}`} className="max-w-28 truncate text-ink-faint">
        {current.branch ?? baseName(current.path)}
      </span>,
      create: base ? {
        label: `New worktree of ${baseName(mount)}`, placeholder: "Worktree name",
        choice: { label: "from", options: list.branches, initial: base },
        onSubmit: async (name, from) => {
          const created = await createWorktree(mount, name, from ?? base)
          await readThenSelect(mount, created.path)
        },
      } : undefined,
      children,
    }
  }

  // Not limited to `mounts`: those are known only from the answer to the request that names these worktrees
  const activeWorktrees = Object.values(active)

  return { activeWorktrees, folder }
}
