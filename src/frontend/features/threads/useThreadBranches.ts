// The branches a new session in a folder can start from, for the desktop's and the phone's start screen.
"use client"

import { useLoaded } from "@/hooks/useLoaded"
import { fetchThreadBranches } from "@/lib/client"
import type { ThreadBranches } from "@/lib/domain/threads"

/** Branches change behind an open screen: after a refused start, `readAgain`. */
export function useThreadBranches(cwd: string | null): { branches: ThreadBranches | null | undefined; readAgain: () => void } {
  const { value: branches, reload } = useLoaded(cwd, fetchThreadBranches)
  return { branches, readAgain: reload }
}

/** The branch to start from: the picked one while it is still offered, else the current one. */
export function startBranchOf(branches: ThreadBranches | null | undefined, picked: string | null): string | null {
  if (picked !== null && (!branches || branches.branches.includes(picked))) return picked
  return branches?.current ?? null
}
