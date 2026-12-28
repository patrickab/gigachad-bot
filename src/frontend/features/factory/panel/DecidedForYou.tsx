// The decisions taken on the owner's behalf, newest first. Each can be overruled once: the correction goes to whoever decided,
// and its row then shows whether it arrived.
"use client"

import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useTabActive } from "@/contexts/TabContext"
import { useNowMs } from "@/hooks/useNowMs"
import { usePageVisible } from "@/hooks/usePolling"
import {
  isThreadSocketOpen, listDecided, NOTICE_REST_MS, observeFactoryChanges, observeThreadSocket, overruleDecided, pacedRuns,
} from "@/lib/client"
import type { DecidedEntry, Overrule } from "@/lib/domain/decisions"
import { ageLabel } from "./decideInbox"
import { describeError } from "@/lib/utils"

const NO_ENTRIES: readonly DecidedEntry[] = []
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-xs text-ink-muted ring-1 ring-ink-muted/40 hover:bg-hover hover:text-ink disabled:opacity-60"

/**
 * The decisions taken in the session `origin`, only the recorded ones when null.
 *
 * - Read when shown and, while shown, on each announced change and each opening of a socket that announces them, never on a timer
 * - A failed read keeps the last entries and sets `readError`
 */
export function useDecidedForYou(origin: string | null, isShown: boolean): {
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
} {
  const [entries, setEntries] = useState<readonly DecidedEntry[]>(NO_ENTRIES)
  const [readError, setReadError] = useState<string | null>(null)
  const latestRead = useRef(0)
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isVisible = isPageVisible && isTabActive && isShown
  const refresh = useCallback(() => {
    const read = ++latestRead.current
    const isCurrent = () => read === latestRead.current
    return listDecided(origin).then(
      (decided) => {
        if (!isCurrent()) return
        setEntries(decided)
        setReadError(null)
      },
      (failure) => isCurrent() && setReadError(describeError(failure)),
    )
  }, [origin])
  useEffect(() => {
    if (!isVisible) return
    // The entries come from the factory's log and the database, each announced on its own socket
    const runs = pacedRuns(refresh, () => NOTICE_REST_MS)
    const readAgain = () => { void runs.ask() }
    const stopNotices = observeFactoryChanges(readAgain, ["decisions"])
    // The read below covers a first opening of the socket while it is under way
    let isFirstOpenCovered = !isThreadSocketOpen()
    const readUnlessCovered = () => {
      if (!isFirstOpenCovered) readAgain()
      isFirstOpenCovered = false
    }
    const stopSocket = observeThreadSocket({ onDecidedChanged: readAgain, onOpen: readUnlessCovered }, { hold: true })
    void runs.ask()?.finally(() => { isFirstOpenCovered = false })
    return () => {
      stopNotices()
      stopSocket()
      runs.stop()
    }
  }, [isVisible, refresh])
  return { entries, readError, refresh }
}

export function DecidedForYouList({ entries, readError, onOverruled }: {
  entries: readonly DecidedEntry[]
  readError: string | null
  /** Called once an overrule was stored. */
  onOverruled: () => void
}) {
  const nowMs = useNowMs()
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <ErrorText className="whitespace-pre-wrap break-words px-1">
        {readError === null ? null : `Decided for you could not be read: ${readError}`}
      </ErrorText>
      <ul className="flex min-w-0 flex-col">
        {entries.map((entry) => (
          <DecidedRow key={entry.id} entry={entry} ageText={ageLabel(entry.at, nowMs)} onOverruled={onOverruled} />
        ))}
      </ul>
    </div>
  )
}

function DecidedRow({ entry, ageText, onOverruled }: { entry: DecidedEntry; ageText: string; onOverruled: () => void }) {
  const [isOverruling, setIsOverruling] = useState(false)
  const canOverrule = entry.overrule === null
  return (
    <li data-decided-id={entry.id} className="flex min-w-0 flex-col gap-1 px-1 py-0.5 text-xs">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 flex-1 truncate text-ink" title={entry.what}>
          {entry.what}
          {entry.alternative !== null && <span className="text-ink-faint"> instead of {entry.alternative}</span>}
        </span>
        <span className="min-w-0 max-w-[30%] truncate text-ink-faint">{entry.decidedBy}</span>
        <span className="shrink-0 tabular-nums text-ink-faint">{ageText}</span>
        {canOverrule && (
          <button type="button" aria-expanded={isOverruling} className={TEXT_BUTTON_CLASS}
            onClick={() => setIsOverruling(!isOverruling)}>Overrule</button>
        )}
      </div>
      {entry.overrule !== null && <OverruleState overrule={entry.overrule} />}
      {canOverrule && isOverruling && <OverruleField entry={entry} onOverruled={onOverruled} />}
    </li>
  )
}

const DELIVERY_LABELS: Record<Overrule["delivery"], string> = {
  sent: "sent",
  pending: "pending: the session is no thread of this app, so nothing sends it later",
  failed: "failed",
}

function OverruleState({ overrule }: { overrule: Overrule }) {
  const isFailed = overrule.delivery === "failed"
  return (
    <div className="flex min-w-0 flex-col pl-3 text-ink-muted">
      <span className="break-words">Overruled: {overrule.correction}</span>
      <span className={isFailed ? "break-words text-danger" : "text-ink-faint"}>
        Delivery {DELIVERY_LABELS[overrule.delivery]}{isFailed && `: ${overrule.deliveryError ?? "no reason given"}`}
      </span>
    </div>
  )
}

function OverruleField({ entry, onOverruled }: { entry: DecidedEntry; onOverruled: () => void }) {
  const [correction, setCorrection] = useState("")
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const isEmpty = correction.trim() === ""
  const send = async () => {
    if (isEmpty || isSending) return
    setIsSending(true)
    try {
      await overruleDecided({ id: entry.id, correction: correction.trim(), decider: entry.decider })
      setError(null)
      onOverruled()
    } catch (failure) {
      setError(describeError(failure))
    } finally {
      setIsSending(false)
    }
  }
  const handleKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    void send()
  }
  return (
    <div className="flex min-w-0 flex-col gap-1 pl-3">
      <div className="flex min-w-0 items-start gap-1">
        <textarea aria-label="Correction" placeholder="Correction" value={correction} readOnly={isSending}
          rows={Math.max(correction.split("\n").length, 1)} onChange={(event) => setCorrection(event.target.value)} onKeyDown={handleKey}
          className="w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-divider placeholder:text-ink-faint focus:ring-divider-strong" />
        <button type="button" disabled={isEmpty || isSending} className={TEXT_BUTTON_CLASS} onClick={() => void send()}>Send</button>
      </div>
      <ErrorText className="whitespace-pre-wrap break-words">{error}</ErrorText>
    </div>
  )
}
