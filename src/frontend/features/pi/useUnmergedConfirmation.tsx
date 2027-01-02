// Asks before a session with unmerged work is archived or deleted, and stores the unsaved text of its editors, which then end.
// Render `dialog` where it stays mounted while the list that asked closes.
"use client"

import { useRef, useState, type ReactNode } from "react"
import { Archive, Trash2 } from "lucide-react"
import { ConfirmDialog } from "@/components/ui/Dialog"
import { saveOpenDocument } from "@/features/editor/openDocuments"
import { unmergedWarning } from "@/features/threads/threadWorkspace"

type Removal = "archive" | "delete"

async function saveSessionEditors(threadId: string) {
  if (!await saveOpenDocument(threadId)) throw new Error("A file being edited in this session could not be saved, its Diff tab says why")
}

export function useUnmergedConfirmation(): {
  /**
   * True at once without unmerged work, else the user's answer. `onAsk` runs before the question shows.
   * A true answer comes once the session's open editors are saved, and rejects when one could not be.
   */
  confirmRemoval: (threadId: string, title: string, action: Removal, onAsk?: () => void) => Promise<boolean>
  dialog: ReactNode
} {
  // Kept after the answer: the dialog fades out with its text
  const [warning, setWarning] = useState<{ action: Removal; text: string }>({ action: "archive", text: "" })
  const [isOpen, setOpen] = useState(false)
  const answer = useRef<((isConfirmed: boolean) => void) | null>(null)
  const settle = (isConfirmed: boolean) => {
    setOpen(false)
    answer.current?.(isConfirmed)
    answer.current = null
  }
  const askUser = async (threadId: string, title: string, action: Removal, onAsk?: () => void) => {
    const found = await unmergedWarning(threadId, title, action)
    if (found === null) return true
    onAsk?.()
    const focused = document.activeElement
    const isConfirmed = await new Promise<boolean>((resolve) => {
      answer.current?.(false)
      answer.current = resolve
      setWarning({ action, text: found })
      setOpen(true)
    })
    if (focused instanceof HTMLElement) focused.focus()
    return isConfirmed
  }
  const confirmRemoval = async (threadId: string, title: string, action: Removal, onAsk?: () => void) => {
    const isConfirmed = await askUser(threadId, title, action, onAsk)
    if (isConfirmed) await saveSessionEditors(threadId)
    return isConfirmed
  }
  const isDelete = warning.action === "delete"
  const label = isDelete ? "Delete" : "Archive"
  const dialog = <ConfirmDialog open={isOpen} icon={isDelete ? Trash2 : Archive} title={`${label} with unmerged changes?`} body={warning.text} confirmLabel={label}
    onConfirm={() => settle(true)} onCancel={() => settle(false)} />
  return { confirmRemoval, dialog }
}
