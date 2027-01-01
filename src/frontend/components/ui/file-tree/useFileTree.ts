// Which branches of a tree are open, optionally remembered on this device.
"use client"

import { useCallback, useMemo, useState } from "react"
import { useStoredString } from "@/hooks/useStoredString"
import { readStorage } from "@/lib/storage"

export interface FileBranchController {
  isExpanded: (id: string) => boolean
  toggleBranch: (id: string) => void
  expand: (id: string) => void
  /** Expand or collapse several branches in one update. */
  set: (changes: Record<string, boolean>) => void
}

function parseSaved(saved: string | null): Record<string, boolean> {
  if (!saved) return {}
  try {
    const parsed = JSON.parse(saved)
    // Older versions stored a list of the expanded branches
    return Array.isArray(parsed) ? Object.fromEntries(parsed.map((id) => [id, true])) : parsed ?? {}
  } catch { return {} }
}

/** Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key. */
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController {
  const [saved, saveExpansion] = useStoredString(storageKey || null)
  const persisted = useMemo(() => parseSaved(saved), [saved])
  const [localExpanded, setLocalExpanded] = useState<Record<string, boolean>>({})
  const expanded = storageKey && saved !== null ? persisted : localExpanded

  const persist = useCallback((next: Record<string, boolean>) => {
    setLocalExpanded(next)
    saveExpansion(JSON.stringify(next))
  }, [saveExpansion])

  const isExpanded = useCallback((id: string) => typeof expanded[id] === "boolean" ? expanded[id] : defaultExpanded.includes(id), [expanded, defaultExpanded])
  const expand = useCallback((id: string) => {
    if (!isExpanded(id)) persist({ ...expanded, [id]: true })
  }, [persist, expanded, isExpanded])
  const toggleBranch = useCallback((id: string) => {
    persist({ ...expanded, [id]: !isExpanded(id) })
  }, [persist, expanded, isExpanded])

  const set = useCallback((changes: Record<string, boolean>) => {
    persist({ ...expanded, ...changes })
  }, [persist, expanded])

  return useMemo(() => ({ isExpanded, toggleBranch, expand, set }), [isExpanded, toggleBranch, expand, set])
}

function parsePaths(saved: string | null): ReadonlySet<string> {
  try {
    const parsed: unknown = JSON.parse(saved ?? "[]")
    return new Set(Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === "string") : [])
  } catch {
    return new Set()
  }
}

/** Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are remembered on this device. */
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> } {
  const [saved, save] = useStoredString(storageKey ?? null)
  const [local, setLocal] = useState<ReadonlySet<string>>(() => new Set())
  const expanded = useMemo(() => storageKey ? parsePaths(saved) : local, [storageKey, saved, local])
  // Read anew, so two changes in one event both land
  const update = useCallback((change: (current: ReadonlySet<string>) => ReadonlySet<string>) => {
    if (storageKey) save(JSON.stringify([...change(parsePaths(readStorage(storageKey)))]))
    else setLocal(change)
  }, [storageKey, save])
  const isExpanded = useCallback((id: string) => expanded.has(id), [expanded])
  const expand = useCallback((id: string) => update((current) => current.has(id) ? current : new Set(current).add(id)), [update])
  const toggleBranch = useCallback((id: string) => update((current) => current.has(id)
    ? new Set([...current].filter((other) => other !== id && !other.startsWith(`${id}/`)))
    : new Set(current).add(id)), [update])
  const set = useCallback((changes: Record<string, boolean>) => update((current) => {
    const next = new Set(current)
    for (const [id, open] of Object.entries(changes)) if (open) next.add(id); else next.delete(id)
    return next
  }), [update])
  return { expanded, isExpanded, toggleBranch, expand, set }
}
