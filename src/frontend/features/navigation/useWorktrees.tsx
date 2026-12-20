// Git worktrees of the mounted roots: listing, switching, creating and removing them, with their questions.
"use client"

import { useState } from "react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { WorktreesIcon } from "@/components/ui/WorktreesIcon"
import { useResourceFamily } from "@/hooks/useResource"
import { useStoredJson } from "@/hooks/useStoredJson"
import {
  ApiError, createWorktree, deleteWorktreeBranch, openDefaultWorktree, removeWorktree, worktreesResource,
  refresh,
} from "@/lib/client"
import type { Worktree } from "@/lib/domain/files"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

const ACTIVE_STORAGE_KEY = "active_worktrees"

/** Error line with a Dismiss button, shown under a worktree row. */
function DismissibleError({ message, onDismiss }: { message: string; onDismiss: () => void }) {
  return <p role="alert" className="flex items-center gap-1 py-0.5 text-[11px] text-danger">
    <span className="min-w-0 flex-1">{message}</span>
    <button onClick={onDismiss} className="rounded px-1 text-ink-muted hover:bg-hover hover:text-ink">Dismiss</button>
  </p>
}

/** Stored mount to worktree map with only its string entries, empty when missing or not an object. */
function parseActive(raw: unknown): Record<string, string> {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return {}
  return Object.fromEntries(Object.entries(raw).filter((entry): entry is [string, string] => typeof entry[1] === "string"))
}

/** Questions after the trash click: force a dirty worktree, offer deleting its branch, force an unmerged branch. */
type RemovalStep = "force" | "branch" | "unmerged"

interface Removal {
  mount: string
  worktree: Worktree
  /** null while git works. */
  step: RemovalStep | null
  error: string
}

const QUESTIONS: Record<RemovalStep, (branch: string) => string> = {
  force: () => "Uncommitted changes are lost. Force remove?",
  branch: (branch) => `Delete branch ${branch}?`,
  unmerged: () => "Branch has unmerged commits. Delete anyway?",
}

const errorText = (error: unknown) => errorMessage(error, String(error))
const isConflict = (error: unknown) => error instanceof ApiError && error.status === 409

/** `3 changed ↑2 ↓1`: uncommitted files, then commits ahead of and behind the base branch. */
function worktreeStatus(worktree: Worktree): string | undefined {
  const parts = [
    worktree.changed_files ? `${worktree.changed_files} changed` : "",
    worktree.ahead ? `↑${worktree.ahead}` : "",
    worktree.behind ? `↓${worktree.behind}` : "",
  ].filter(Boolean)
  return parts.length ? parts.join(" ") : undefined
}

/** Worktrees of every clone mount: which one each mount shows, and its sidebar "Worktrees" folder. Every tab shares the lists. */
export function useWorktrees(mounts: string[]) {
  // A mount whose worktrees fail to load shows no "Worktrees" folder, the next tab switch tries again.
  const lists = useResourceFamily(null, worktreesResource, mounts)
  const [removal, setRemoval] = useState<Removal | null>(null)
  const [defaultError, setDefaultError] = useState<{ mount: string; error: string } | null>(null)
  const [active, updateActive] = useStoredJson(ACTIVE_STORAGE_KEY, parseActive)

  const load = (mount: string) => refresh(worktreesResource(mount))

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

  const selectDefault = async (mount: string) => {
    setDefaultError(null)
    try {
      const checkout = await openDefaultWorktree(mount)
      setActive(mount, checkout.path === mount ? null : checkout.path)
      await load(mount)
    } catch (error) {
      setDefaultError({ mount, error: errorText(error) })
    }
  }

  const finish = (mount: string) => {
    setRemoval(null)
    void load(mount)
  }

  const removed = (current: Removal) => {
    if (active[current.mount] === current.worktree.path) setActive(current.mount, null)
    if (current.worktree.branch) setRemoval({ ...current, step: "branch", error: "" })
    else finish(current.mount)
  }

  const startRemoval = async (mount: string, worktree: Worktree) => {
    const current: Removal = { mount, worktree, step: null, error: "" }
    setRemoval(current)
    try {
      await removeWorktree(mount, worktree.path)
      removed(current)
    } catch (error) {
      setRemoval(isConflict(error) ? { ...current, step: "force" } : { ...current, error: errorText(error) })
    }
  }

  const answer = async (current: Removal, yes: boolean) => {
    if (!yes || !current.step) return finish(current.mount)
    setRemoval({ ...current, step: null, error: "" })
    try {
      if (current.step === "force") {
        await removeWorktree(current.mount, current.worktree.path, true)
        return removed(current)
      }
      await deleteWorktreeBranch(current.mount, current.worktree.branch ?? "", current.step === "unmerged")
      finish(current.mount)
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
    {current.error && <DismissibleError message={current.error} onDismiss={() => finish(current.mount)} />}
  </>

  const folder = (mount: string): FileTreeItem<string> | null => {
    const list = lists[mount]
    if (!list?.is_clone) return null
    const current = shown(mount)
    const base = list.default_base
    const defaultBranch = list.default_branch
    const defaultCheckout = list.worktrees.find((worktree) => worktree.branch === defaultBranch)
    // Only the clone, the shown checkout and worktrees mounted on their own: agent worktrees would bury them.
    const listed = list.worktrees.filter((worktree) =>
      worktree.is_main || worktree === defaultCheckout || worktree.path === current?.path || mounts.includes(worktree.path))
    const children: FileTreeItem<string>[] = listed
      .sort((left, right) => Number(right === defaultCheckout) - Number(left === defaultCheckout) || Number(right.is_main) - Number(left.is_main))
      .map((worktree) => ({
        id: `worktree:${worktree.path}`, label: worktree.branch ?? baseName(worktree.path), type: "element",
        badge: worktreeStatus(worktree),
        isActive: worktree.path === current?.path,
        onSelect: () => setActive(mount, worktree.is_main ? null : worktree.path),
        onDelete: worktree.is_main || removal ? undefined : () => void startRemoval(mount, worktree),
        detail: removal?.worktree.path === worktree.path ? removalDetail(removal) : undefined,
      }))
    if (defaultBranch && !defaultCheckout) children.unshift({
      id: `default-worktree:${mount}`, label: defaultBranch, type: "element",
      onSelect: () => void selectDefault(mount),
      detail: defaultError?.mount === mount ? <DismissibleError message={defaultError.error} onDismiss={() => setDefaultError(null)} /> : undefined,
    })
    return {
      id: `worktrees:${mount}`, label: "Worktrees", icon: WorktreesIcon, type: "folder",
      meta: current && <span aria-label={`Selected checkout: ${current.branch ?? baseName(current.path)}`} className="max-w-28 truncate text-ink-faint">
        {current.branch ?? baseName(current.path)}
      </span>,
      create: base ? {
        label: `New worktree of ${baseName(mount)}`, placeholder: "Worktree name",
        choice: { label: "from", options: list.branches, initial: base },
        onSubmit: async (name, from) => {
          const created = await createWorktree(mount, name, from ?? base)
          setActive(mount, created.path)
          await load(mount)
        },
      } : undefined,
      children,
    }
  }

  /** Worktree paths the mounts show instead of their clone, for the file tree request. */
  const activeWorktrees = mounts.map((mount) => active[mount]).filter(Boolean)

  return { activeWorktrees, folder }
}
