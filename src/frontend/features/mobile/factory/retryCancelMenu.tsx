// The menu of a factory task or wave on the phone: a header button and its sheet, offering the retry and cancel the factory
// accepts now. Cancelling asks once more.
"use client"

import { useState, type ReactNode } from "react"
import { Ban, MoreHorizontal, RotateCw } from "lucide-react"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { callFactory } from "@/lib/client"
import { BottomSheet, ICON_BUTTON, SheetRow } from "../ui"

/** `error` is why the last retry or cancel was refused, "" when none. */
export function useRetryCancelMenu({ subject, id, actions, refresh }: {
  subject: "task" | "wave"
  id: string
  /** The factory's actions its state accepts now. */
  actions: readonly string[]
  refresh: () => Promise<unknown>
}): { menu: ReactNode; error: string } {
  const [isOpen, setOpen] = useState(false)
  const [confirmsCancel, setConfirmsCancel] = useState(false)
  const close = () => { setOpen(false); setConfirmsCancel(false) }
  const { run, error } = useAsyncAction(async (command: "retry" | "cancel") => {
    close()
    await callFactory(`${subject}s.${command}`, { id })
    await refresh()
  }, (command) => `The ${subject} could not ${command}`)

  const canRetry = actions.includes(`${subject}s.retry`)
  const canCancel = actions.includes(`${subject}s.cancel`)
  const title = subject === "task" ? "Task" : "Wave"
  const menu = <>
    {(canRetry || canCancel) && <button type="button" aria-label={`${title} actions`} onClick={() => setOpen(true)} className={ICON_BUTTON}><MoreHorizontal className="h-5 w-5" aria-hidden="true" /></button>}
    <BottomSheet title={confirmsCancel ? `Cancel this ${subject}?` : title} isOpen={isOpen} onClose={close}>
      {canRetry && !confirmsCancel && <SheetRow icon={RotateCw} label="Retry" onClick={() => void run("retry")} />}
      {canCancel && <SheetRow icon={Ban} danger label={confirmsCancel ? "Yes, cancel it" : `Cancel the ${subject}`} onClick={() => confirmsCancel ? void run("cancel") : setConfirmsCancel(true)} />}
      {confirmsCancel && <SheetRow label="Keep it running" onClick={close} />}
    </BottomSheet>
  </>
  return { menu, error }
}
