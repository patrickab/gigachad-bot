// The branches a new session in a folder can start from, for the desktop's and the phone's start screen.
// They change behind an open screen, e.g. when the setup form switches worktrees off: after a refused start read them again.
"use client"

import { useCallback, useState } from "react"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchThreadBranches } from "@/lib/client"
import type { ThreadBranches } from "@/lib/domain/threads"

/** A new function each time, which `useLoaded` takes as a new read. */
const freshRead = () => (cwd: string) => fetchThreadBranches(cwd)

export function useThreadBranches(cwd: string | null): { branches: ThreadBranches | null | undefined; readAgain: () => void } {
  const [read, setRead] = useState(freshRead)
  const { value: branches } = useLoaded(cwd, read)
  const readAgain = useCallback(() => setRead(freshRead), [])
  return { branches, readAgain }
}

/** The branch to start from: the picked one while it is still offered, else the current one. */
export function startBranchOf(branches: ThreadBranches | null | undefined, picked: string | null): string | null {
  if (picked !== null && (!branches || branches.branches.includes(picked))) return picked
  return branches?.current ?? null
}
