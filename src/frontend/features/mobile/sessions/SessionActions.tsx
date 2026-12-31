// The actions on one session as rows of a bottom sheet. Deleting, and archiving with unmerged work, asks once more and names
// that work. A deleted session's or chat's draft on this phone goes with it.
"use client"

import { useState } from "react"
import { Archive, ArchiveRestore, Pin, PinOff, Trash2 } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { unmergedWarning } from "@/features/threads/threadWorkspace"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { archiveSessionRow, cascadeDelete, deleteSessionRow, pinSessionRow, type SessionRow } from "@/lib/client"
import { chatDraftKey } from "../chat/newChat"
import { forgetDraft, threadDraftKey } from "../drafts"
import { SheetRow } from "../ui"

/** Deleting a chat takes its branches along, as on the desktop. */
export function ChatActions({ historyFile, onGone }: { historyFile: string; onGone: () => void }) {
  const [isConfirming, setConfirming] = useState(false)
  const { run: remove, error } = useAsyncAction(async () => {
    const { deleted } = await cascadeDelete(historyFile)
    deleted.forEach((deletedFile) => forgetDraft(chatDraftKey(deletedFile)))
    onGone()
  }, "The chat could not be deleted")
  return <>
    <ErrorText className="px-3 py-1">{error}</ErrorText>
    <SheetRow icon={Trash2} danger label={isConfirming ? "Yes, delete this chat" : "Delete"} onClick={() => isConfirming ? void remove() : setConfirming(true)} />
    {isConfirming && <SheetRow label="Keep it" onClick={() => setConfirming(false)} />}
  </>
}

export function SessionActions({ row, onDone, onGone }: {
  row: SessionRow
  onDone: () => void
  /** The session left the list: archived or deleted. */
  onGone?: () => void
}) {
  const [isConfirming, setConfirming] = useState(false)
  const [warning, setWarning] = useState<string | null>(null)
  const { run, pending: isBusy, error } = useAsyncAction((action: () => Promise<void>) => action(), "The session could not be changed")
  const { archived } = row.thread
  const pin = async () => {
    await pinSessionRow(row, !row.pinned)
    onDone()
  }
  const archive = async () => {
    await archiveSessionRow(row, !archived)
    onDone()
    if (!archived) onGone?.()
  }
  const remove = async () => {
    await deleteSessionRow(row)
    forgetDraft(threadDraftKey(row.key))
    onDone()
    onGone?.()
  }
  const askToArchive = async () => {
    const found = archived ? null : await unmergedWarning(row.key, row.title, "archive")
    if (found === null) return archive()
    setWarning(found)
  }
  const askToDelete = async () => {
    setWarning(await unmergedWarning(row.key, row.title, "delete"))
    setConfirming(true)
  }
  const warningText = warning !== null && <p className="break-words px-3 py-1 text-sm text-ink-muted">{warning}</p>
  const keep = () => {
    setConfirming(false)
    setWarning(null)
  }
  if (warning !== null && !isConfirming) return <>
    <ErrorText className="px-3 py-1">{error}</ErrorText>
    {warningText}
    <SheetRow icon={Archive} disabled={isBusy} label="Yes, archive this session" onClick={() => void run(archive)} />
    <SheetRow label="Keep it" onClick={keep} />
  </>
  if (isConfirming) return <>
    <ErrorText className="px-3 py-1">{error}</ErrorText>
    {warningText}
    <SheetRow icon={Trash2} danger disabled={isBusy} label="Yes, delete this session" onClick={() => void run(remove)} />
    <SheetRow label="Keep it" onClick={keep} />
  </>
  return <>
    <ErrorText className="px-3 py-1">{error}</ErrorText>
    <SheetRow icon={row.pinned ? PinOff : Pin} disabled={isBusy} label={row.pinned ? "Unpin" : "Pin"} onClick={() => void run(pin)} />
    <SheetRow icon={archived ? ArchiveRestore : Archive} disabled={isBusy} label={archived ? "Restore" : "Archive"} onClick={() => void run(askToArchive)} />
    <SheetRow icon={Trash2} danger disabled={isBusy} label="Delete" onClick={() => void run(askToDelete)} />
  </>
}
