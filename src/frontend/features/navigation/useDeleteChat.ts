// Deletes a chat together with its branches, after a time in which the user can undo it.
"use client"

import { useCallback } from "react"
import { useBranchActions } from "@/features/navigation/BranchContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { baseName } from "@/lib/paths"

export function useDeleteChat() {
  const { cascadeDelete } = useBranchActions()
  const { schedule } = useUndoDelete()
  return useCallback((file: string) => {
    schedule(`history:${file}`, baseName(file), async () => { await cascadeDelete(file) })
  }, [cascadeDelete, schedule])
}
