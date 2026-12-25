// The actions on one session as the rows of a bottom sheet: pin, archive and delete an agent session (sessions list and
// thread screen), delete a chat. Deleting asks once more in the same sheet.
"use client"

import { useState } from "react"
import { Archive, ArchiveRestore, Pin, PinOff, Trash2 } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { archiveSessionRow, cascadeDelete, deleteSessionRow, pinSessionRow, type SessionRow } from "@/lib/client"
import { describeError } from "@/lib/utils"
import { SheetRow } from "../ui"

/** Deleting a chat takes its branches along, as on the desktop. */
export function ChatActions({ historyFile, onGone }: { historyFile: string; onGone: () => void }) {
  const [isConfirming, setConfirming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const remove = () => cascadeDelete(historyFile).then(onGone, (reason: unknown) => setError(describeError(reason)))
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
  const [isBusy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const run = async (action: () => Promise<unknown>, isGone: boolean) => {
    setBusy(true)
    setError(null)
    try {
      await action()
      onDone()
      if (isGone) onGone?.()
    } catch (reason) {
      setError(describeError(reason))
    } finally {
      setBusy(false)
    }
  }
  const { archived } = row.thread
  if (isConfirming) return <>
    <ErrorText className="px-3 py-1">{error}</ErrorText>
    <SheetRow icon={Trash2} danger disabled={isBusy} label="Yes, delete this session" onClick={() => void run(() => deleteSessionRow(row), true)} />
    <SheetRow label="Keep it" onClick={() => setConfirming(false)} />
  </>
  return <>
    <ErrorText className="px-3 py-1">{error}</ErrorText>
    <SheetRow icon={row.pinned ? PinOff : Pin} disabled={isBusy} label={row.pinned ? "Unpin" : "Pin"} onClick={() => void run(() => pinSessionRow(row, !row.pinned), false)} />
    <SheetRow icon={archived ? ArchiveRestore : Archive} disabled={isBusy} label={archived ? "Restore" : "Archive"} onClick={() => void run(() => archiveSessionRow(row, !archived), !archived)} />
    <SheetRow icon={Trash2} danger disabled={isBusy} label="Delete" onClick={() => setConfirming(true)} />
  </>
}
