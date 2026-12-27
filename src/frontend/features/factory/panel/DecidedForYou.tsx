// The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api,
// `GET /api/decisions/decided?origin=`), newest first as the backend sends them, each overrulable once.
// - `useDecidedForYou` reads on `refresh` and, while `isShown`, its app tab is in front and the page is visible, at once,
//   on a factory notice of `decisions` (contract change-topics), on the thread socket's `decided_changed` (contract
//   decision-push) and on an open of the thread socket or reopen of the factory's: never on a timer, as each read starts a
//   factory process. Hidden it holds no socket. The last entries stay meanwhile
// - A thread socket's first open while the read of showing is still under way reads nothing more: that read covers it
// - The announced reads share one pacing (`pacedRuns`): never two at a time, `NOTICE_REST_MS` apart
// - A read superseded by a newer one (also after `origin` changed) is ignored
// - A failed read keeps the last entries and reports its error, which the list shows above them
// - A row: what was decided, the rejected alternative when recorded, who decided, how long ago; "Overrule" opens a field that posts
//   the correction with the entry's id and decider (`overruleDecided`), then `onOverruled` re-reads the list
// - An overruled row shows the correction and its delivery: sent, pending (its session is no thread of the app; nothing
//   sends it later) or failed with its error
// FactorySidebar.tsx mounts the list at the Plans panel's end, inside its own collapsible section.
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
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-xs text-ink-muted ring-1 ring-ink-muted/40 hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-60"

/** The decided entries of the session `origin` (recorded ones only when null), read while shown whenever a change of them is announced. */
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
    // Started inside a promise so even a synchronous failure counts as a failed read
    return Promise.resolve().then(() => listDecided(origin)).then(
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

/** The entries one line each, the read error above them. */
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

/** The owner's correction: Enter or the button sends it, a refused post shows its message. */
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
          className="w-full min-w-0 resize-none rounded bg-surface-elevated px-1 text-xs text-ink outline-none ring-1 ring-ink-muted/40 placeholder:text-ink-faint focus:ring-ink-muted/70" />
        <button type="button" disabled={isEmpty || isSending} className={TEXT_BUTTON_CLASS} onClick={() => void send()}>Send</button>
      </div>
      <ErrorText className="whitespace-pre-wrap break-words">{error}</ErrorText>
    </div>
  )
}
