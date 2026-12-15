// The Factory sidebar's release indicator: whether the running factory is behind its repository's master, and promoting it.
// - Polls `release.status` of `FACTORY_REPO` while mounted (the sidebar exists): every 30 s, every 3 s while a promotion runs
// - `FactoryReleaseRow` wraps the sidebar's tab row: a warm tint and the promote button only while behind or promoting;
//   otherwise it renders the row exactly as before
// - The button promotes only when the status says `canPromote`; else its tooltip says why. A refused promotion, a failed
//   one (with its log path) and a status that cannot be read are shown, never dropped
// - The outcome of a promotion shows only for one this panel watched run (it saw it running or started it)
// - Consumes `callFactory` and `parseFactoryAnswer`; rendered by ./FactorySidebar
"use client"

import { useCallback, useId, useState, type ReactNode } from "react"
import { RefreshCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { surfaceClass } from "@/components/ui/PillPopover"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { usePolling } from "@/hooks/usePolling"
import { callFactory } from "@/lib/backend/api"
import { FACTORY_REPO, type FactoryReleaseStatus } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { cn, errorMessage } from "@/lib/utils"

const IDLE_POLL_MS = 30_000
const PROMOTING_POLL_MS = 3_000

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`

/** Why a promotion cannot start now, null when it can. */
function promotionBlocker(status: FactoryReleaseStatus): string | null {
  if (status.canPromote) return null
  if (status.promoting) return "A promotion is running"
  const { tasks, waves } = status.running
  const runningParts = [tasks > 0 && plural(tasks, "task"), waves > 0 && plural(waves, "wave")].filter(Boolean)
  if (runningParts.length > 0) return `${runningParts.join(" and ")} running`
  if (!status.behind) return "Nothing to promote"
  return "The factory refuses a promotion now"
}

/** The latest `release.status`, polled; `problem` when the last read failed. */
function useReleaseStatus() {
  const [status, setStatus] = useState<FactoryReleaseStatus | null>(null)
  const [problem, setProblem] = useState("")
  const [isWatchingPromotion, setWatchingPromotion] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const parsed = parseFactoryAnswer("release.status", await callFactory<unknown>("release.status", { repo: FACTORY_REPO }))
      if (!parsed.ok) {
        setProblem(parsed.problem)
        return
      }
      setProblem("")
      setStatus(parsed.answer)
      if (parsed.answer.promoting) setWatchingPromotion(true)
    } catch (cause) {
      setProblem(errorMessage(cause, "The release status could not be read"))
    }
  }, [])
  usePolling(refresh, { intervalMs: status?.promoting ? PROMOTING_POLL_MS : IDLE_POLL_MS })
  return { status, problem, refresh, isWatchingPromotion, setWatchingPromotion }
}

/** The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master. */
export function FactoryReleaseRow({ children }: { children: ReactNode }) {
  const { status, problem, refresh, isWatchingPromotion, setWatchingPromotion } = useReleaseStatus()
  const promote = useCallback(async () => {
    await callFactory("release.promote", { repo: FACTORY_REPO })
    setWatchingPromotion(true)
    await refresh()
  }, [refresh, setWatchingPromotion])
  const promotion = useAsyncAction(promote, "The promotion could not start")

  const isBehind = status !== null && (status.behind || status.promoting)
  const lastPromotion = status?.lastPromotion ?? null
  const hasWatchedOutcome = isWatchingPromotion && status !== null && !status.promoting && lastPromotion !== null
  const isPromoted = hasWatchedOutcome && lastPromotion.state === "ok"
  const isFailed = hasWatchedOutcome && lastPromotion.state === "failed"
  return (
    <>
      <div data-release-behind={isBehind || undefined}
        className={cn("flex shrink-0 items-center gap-1 px-2 pb-2", isBehind && "bg-warning/10 pt-2")}>
        {isBehind && <PromoteButton status={status} isStarting={promotion.pending} onPromote={() => void promotion.run()} />}
        {children}
      </div>
      <div className="px-2 font-sans text-xs empty:hidden">
        {isPromoted && <p role="status" className="pb-2 text-ink-muted">The new release is active. Open Pi sessions need /reload to use it.</p>}
        {isFailed && <ErrorText className="pb-2">The promotion failed: {lastPromotion.error ?? "no reason given"}. Log: {lastPromotion.log}</ErrorText>}
        <ErrorText className="pb-2">{promotion.error}</ErrorText>
        {problem && <p className="pb-2 text-ink-faint">Release status unavailable: {problem}</p>}
      </div>
    </>
  )
}

/** The reload-style button promoting the release; its tooltip lists the commits waiting and why it is disabled. */
function PromoteButton({ status, isStarting, onPromote }: { status: FactoryReleaseStatus; isStarting: boolean; onPromote: () => void }) {
  const tooltipId = useId()
  const blocker = isStarting ? "The promotion is starting" : promotionBlocker(status)
  const isEnabled = blocker === null
  const unlistedCount = status.ahead - status.commits.length
  return (
    <div className="group relative">
      <button type="button" aria-label="Promote the factory release" aria-disabled={!isEnabled} aria-describedby={tooltipId}
        onClick={() => { if (isEnabled) onPromote() }}
        className={cn("flex h-7 w-7 items-center justify-center rounded-md text-warning transition-colors",
          "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted",
          isEnabled ? "hover:bg-hover" : "cursor-not-allowed opacity-60")}>
        <RefreshCw aria-hidden className={cn("h-3.5 w-3.5", status.promoting && "animate-spin motion-reduce:animate-none")} />
      </button>
      <div id={tooltipId} role="tooltip"
        className={cn(surfaceClass, "absolute left-0 top-full z-20 mt-1 hidden w-72 flex-col gap-1 p-2 font-sans text-xs text-ink",
          "group-focus-within:flex group-hover:flex")}>
        <p className="font-medium">
          {status.promoting ? "Promoting the factory to master" : `${plural(status.ahead, "commit")} not promoted`}
        </p>
        <ul className="flex flex-col gap-0.5 text-ink-muted">
          {status.commits.map((subject, index) => <li key={index} className="truncate">{subject}</li>)}
          {unlistedCount > 0 && <li className="text-ink-faint">and {unlistedCount} more</li>}
        </ul>
        {blocker !== null && <p className="text-warning">{blocker}</p>}
      </div>
    </div>
  )
}
