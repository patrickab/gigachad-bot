// Deletes a chat together with its branches, after a time in which the user can undo it.
// Their unsent drafts go once they are deleted.
"use client"

import { useCallback } from "react"
import { useBranchActions } from "@/features/navigation/BranchContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { forgetComposerDraft, tabDraftKey } from "@/features/conversation/composer/useComposerDraft"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import { baseName } from "@/lib/paths"

function forgetSavedChatDraft(historyFile: string): void {
  // The tab id does not count in the draft key of a saved chat
  forgetComposerDraft(tabDraftKey("", parseHistoryFile(historyFile).slug, historyFile))
}

export function useDeleteChat() {
  const { cascadeDelete } = useBranchActions()
  const { schedule } = useUndoDelete()
  return useCallback((file: string) => {
    schedule(`history:${file}`, baseName(file), async () => {
      const deletedFiles = await cascadeDelete(file)
      deletedFiles.forEach(forgetSavedChatDraft)
    })
  }, [cascadeDelete, schedule])
}
