// The factory overview's release indicator: whether the running factory is behind its repository's master, and the button that promotes it.
// A promotion's outcome shows only if this panel started it or saw it run.
"use client"

import { useCallback, useId, useState, type ReactNode } from "react"
import { RefreshCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { surfaceClass } from "@/components/ui/PillPopover"
import { useTabActive } from "@/contexts/TabContext"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { RUNNING_FALLBACK_MS } from "@/hooks/useFactoryNotices"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { usePolling } from "@/hooks/usePolling"
import { callFactory, FACTORY_VIEWS } from "@/lib/client"
import { FACTORY_REPO, type FactoryPromotion, type FactoryReleaseStatus } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"

const RELEASE_PARAMS = { repo: FACTORY_REPO }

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

const lastStartOf = (status: FactoryReleaseStatus) => status.lastPromotion?.startedAt ?? ""

/** The latest release status, kept current while shown, and whether the promotion this panel watches has ended. */
function useReleaseStatus(isShown: boolean) {
  const isTabActive = useTabActive()
  /** `startedAt` of the watched promotion, "" without one. */
  const [watchedStart, setWatchedStart] = useState("")
  const isReadBeforeWatchedStart = (read: FactoryReleaseStatus) => lastStartOf(read) < watchedStart
  const isPromotionUnfinished = (read: FactoryReleaseStatus) => read.promoting || isReadBeforeWatchedStart(read)
  const { answer: status = null, error: problem, refresh } = useFactoryRead(
    FACTORY_VIEWS.releaseIndicator.status(FACTORY_REPO), { isShown, isUrgent: isPromotionUnfinished },
  )
  if (status?.promoting && lastStartOf(status) > watchedStart) setWatchedStart(lastStartOf(status))

  const isStatusOutdated = status !== null && isReadBeforeWatchedStart(status)
  const isUnfinished = status !== null && isPromotionUnfinished(status)
  // A killed promotion sends no notice. Polling begins with a read, which also shows a promotion just started
  usePolling(refresh, { intervalMs: RUNNING_FALLBACK_MS, active: isShown && isTabActive && isUnfinished })
  const hasWatchedOutcome = watchedStart !== "" && !isUnfinished
  return { status, problem, isStatusOutdated, hasWatchedOutcome, setWatchedStart }
}

/** `children` as a row, tinted and with a promote button while the factory is behind its master. */
export function FactoryReleaseRow({ isShown, children }: {
  /** False while mounted but hidden: the release status is then not read. */
  isShown: boolean
  children: ReactNode
}) {
  const { status, problem, isStatusOutdated, hasWatchedOutcome, setWatchedStart } = useReleaseStatus(isShown)
  const promote = useCallback(async () => {
    const started = await callFactory<FactoryPromotion>("release.promote", RELEASE_PARAMS)
    setWatchedStart(started.startedAt)
  }, [setWatchedStart])
  const promotion = useAsyncAction(promote, "The promotion could not start")

  const isBehind = status !== null && (status.behind || status.promoting)
  const watchedOutcome = hasWatchedOutcome ? status?.lastPromotion : null
  return (
    <>
      <div data-release-behind={isBehind || undefined}
        className={cn("flex shrink-0 flex-wrap items-center gap-1 px-2 pb-2", isBehind && "bg-warning/10 pt-2")}>
        {isBehind && <PromoteButton status={status} isStarting={promotion.pending || isStatusOutdated} onPromote={() => void promotion.run()} />}
        {children}
      </div>
      <div className="px-2 font-sans text-xs empty:hidden">
        {watchedOutcome?.state === "ok" && <p role="status" className="pb-2 text-ink-muted">The new release is active. Open Pi sessions need /reload to use it.</p>}
        {watchedOutcome?.state === "failed" && <ErrorText className="pb-2">The promotion failed: {watchedOutcome.error ?? "no reason given"}. Log: {watchedOutcome.log}</ErrorText>}
        <ErrorText className="pb-2">{promotion.error}</ErrorText>
        {problem && <p className="pb-2 text-ink-faint">Release status unavailable: {problem}</p>}
      </div>
    </>
  )
}

/** Its tooltip lists the commits waiting and why it is disabled. */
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
