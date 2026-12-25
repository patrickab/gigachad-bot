// The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api,
// `GET /api/decisions/decided?origin=`), newest first as the backend sends them, each overrulable once.
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
// - `useDecidedForYou` polls every `DECIDED_POLL_MS` while visible (page, app tab, `isShown`), at once when shown again,
//   and reads on `refresh`; a failed read keeps the last entries and reports its error, which the list shows above them
=======
// - `useDecidedForYou` reads on `refresh` and, while `isShown`, its app tab is in front and the page is visible, at once and
//   every `DECIDED_POLL_MS`: each read starts a factory process. The last entries stay meanwhile
// - A failed read keeps the last entries and reports its error, which the list shows above them
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
// - A row: what was decided, the rejected alternative when recorded, who decided, how long ago; "Overrule" opens a field that posts
//   the correction with the entry's id and decider (`overruleDecided`), then `onOverruled` re-reads the list
// - An overruled row shows the correction and its delivery: sent, pending (its session is no thread of the app; nothing
//   sends it later) or failed with its error
// FactorySidebar.tsx mounts the list at the Plans panel's end, inside its own collapsible section.
// - A read superseded by a newer one (also after `origin` changed) is ignored
"use client"

import { useCallback, useRef, useState, type KeyboardEvent } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useTabActive } from "@/contexts/TabContext"
import { useNowMs } from "@/hooks/useNowMs"
import { usePolling } from "@/hooks/usePolling"
import { listDecided, overruleDecided } from "@/lib/client"
import type { DecidedEntry, Overrule } from "@/lib/domain/decisions"
import { ageLabel } from "./decideInbox"
import { describeError } from "@/lib/utils"

const DECIDED_POLL_MS = 30_000
const NO_ENTRIES: readonly DecidedEntry[] = []
const TEXT_BUTTON_CLASS = "shrink-0 rounded px-1 text-xs text-ink-muted ring-1 ring-ink-muted/40 hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-60"

<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
/** The decided entries of the session `origin` (recorded ones only when null), polled while the view is visible. */
export function useDecidedForYou(origin: string | null, isShown = true): {
=======
/** The decided entries of the session `origin` (recorded ones only when null), read every `DECIDED_POLL_MS` while shown. */
export function useDecidedForYou(origin: string | null, isShown: boolean): {
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
} {
  const [entries, setEntries] = useState<readonly DecidedEntry[]>(NO_ENTRIES)
  const [readError, setReadError] = useState<string | null>(null)
  const latestRead = useRef(0)
  const isTabActive = useTabActive()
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
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
  usePolling(refresh, { intervalMs: DECIDED_POLL_MS, active: isTabActive && isShown, restartKey: origin ?? "" })
=======
  useEffect(() => {
    isMounted.current = true
    return () => { isMounted.current = false }
  }, [])
  const isTabActive = useTabActive()
  usePolling(refresh, { intervalMs: DECIDED_POLL_MS, active: isShown && isTabActive, restartKey: origin ?? "" })
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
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
