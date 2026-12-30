// The sidebar's meters of how much of each model provider's limits is used, and the poll that keeps them current.
"use client"

import dynamic from "next/dynamic"
import { useCallback, useEffect, useId, useRef, useState, useSyncExternalStore, type MouseEvent, type PointerEvent, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { BarChart3, RefreshCw } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { Meter } from "@/components/ui/Meter"
import { surfaceClass } from "@/components/ui/PillPopover"
import { cn } from "@/lib/utils"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useOutsidePress } from "@/hooks/useOutsidePress"
import { usePolling } from "@/hooks/usePolling"
import { isUnwatched } from "@/lib/perf/requestHeaders"
import { useQuietResource } from "@/hooks/useResource"
import { claudeAccountsResource, claudeApiKeysResource, providerUsageResource, refreshProviderUsage, type ApiCredit } from "@/lib/client"
import type { ProviderUsageReport } from "@/lib/domain/types"
import { useHostAccess } from "@/contexts/SettingsContext"
import { ClaudeAccountMenu, minutesUntil } from "./ClaudeAccounts"
import { formatReset } from "./formatReset"
import { useSidebar } from "./SidebarContext"

const LazyUsageDashboard = dynamic(
  () => import("./UsageDashboard").then((m) => ({ default: m.UsageDashboard })),
  { ssr: false },
)

const REFRESH_INTERVAL_MS = 5 * 60_000
const HIGH_USAGE_PERCENT = 100

const HEADER_ACTION_CLASS = "absolute top-0.5 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover/usage:opacity-100 disabled:opacity-100 [@media(hover:none)]:opacity-100"

/** Shown while Pi has no Claude login, so the owner can still choose or add an account. */
const NO_CLAUDE_LOGIN: ProviderUsageReport = { provider: "anthropic", no_limits: true, windows: [] }

const isHigh = (percent: number) => percent >= HIGH_USAGE_PERCENT

const windowLabel = (percent: number) => cn("tabular-nums", isHigh(Math.round(percent)) && "text-danger")

const CARD_DELAY_MS = 300
const CARD_GAP_PX = 8
const CARD_MAX_WIDTH_PX = 256

type Point = { x: number; y: number }

/** Up and to the right of a point, moved left where the window ends. */
const cardPlace = ({ x, y }: Point) => ({
  left: Math.max(CARD_GAP_PX, Math.min(x + CARD_GAP_PX, window.innerWidth - CARD_MAX_WIDTH_PX - CARD_GAP_PX)),
  bottom: window.innerHeight - y + CARD_GAP_PX,
  maxWidth: CARD_MAX_WIDTH_PX,
})

const creditText = (credit: ApiCredit) => credit.is_exhausted
  ? "API credits used up or key refused"
  : `API: about $${credit.spent_usd.toFixed(2)} of $${credit.monthly_usd} spent`

/** A provider's meters. A mouse resting on a percentage, a tap or Enter shows a card with the reset times and API credits. */
function Limits({ report, credits }: { report: ProviderUsageReport; credits: readonly ApiCredit[] }) {
  const metersRef = useRef<HTMLButtonElement>(null)
  const showTimer = useRef<number | undefined>(undefined)
  const cursor = useRef<Point>({ x: 0, y: 0 })
  const [anchor, setAnchor] = useState<Point | null>(null)
  const cardId = useId()
  const resetting = report.windows.filter((window) => window.resets_in_minutes != null)
  const hasDetails = resetting.length + credits.length > 0

  const hide = useCallback(() => {
    window.clearTimeout(showTimer.current)
    setAnchor(null)
  }, [])
  useOutsidePress(metersRef, hide, { active: anchor !== null })
  useEscapeLayer(hide, anchor !== null)
  useEffect(() => () => window.clearTimeout(showTimer.current), [])

  const followCursor = (event: PointerEvent) => {
    cursor.current = { x: event.clientX, y: event.clientY }
    setAnchor((shown) => shown && cursor.current)
  }
  const percentageHover = {
    onPointerEnter: (event: PointerEvent) => {
      if (event.pointerType !== "mouse") return
      followCursor(event)
      showTimer.current = window.setTimeout(() => setAnchor(cursor.current), CARD_DELAY_MS)
    },
    onPointerMove: (event: PointerEvent) => { if (event.pointerType === "mouse") followCursor(event) },
    onPointerLeave: (event: PointerEvent) => { if (event.pointerType === "mouse") hide() },
  }
  const toggle = (event: MouseEvent<HTMLButtonElement>) => {
    window.clearTimeout(showTimer.current)
    const isFromKeyboard = event.detail === 0
    const meters = event.currentTarget.getBoundingClientRect()
    const pressed = isFromKeyboard ? { x: meters.right, y: meters.top } : { x: event.clientX, y: event.clientY }
    setAnchor(anchor ? null : pressed)
  }

  return <>
    <button
      ref={metersRef} aria-expanded={anchor !== null} aria-describedby={anchor ? cardId : undefined}
      onBlur={hide} onClick={toggle}
      className="mt-0.5 block w-full rounded text-left text-[10px] leading-[0.875rem] text-ink-faint"
    >
      {/* Fixed widths line up the limits of all providers */}
      {report.windows.map((window) => <span key={window.id} className="grid grid-cols-[1fr_1.75rem_1.5rem] items-center gap-x-2">
        <Meter percent={window.percent} />
        <span className="whitespace-nowrap text-right">{window.id}</span>
        <span {...percentageHover} className={cn("text-right text-ink-subtle", windowLabel(window.percent))}>{Math.round(window.percent)}%</span>
      </span>)}
    </button>
    {/* User-approved exception to the UI guide's "No hover tooltips": the reset times would crowd the meters */}
    {anchor && hasDetails && createPortal(
      <div id={cardId} role="tooltip" style={cardPlace(anchor)} className={cn(surfaceClass, "motion-fade-in pointer-events-none fixed w-max z-[80] space-y-0.5 px-3 py-2 text-[11px] text-ink-muted")}>
        {resetting.map((window) => <div key={window.id} className="flex justify-between gap-3">
          <span className="text-ink-faint">{window.id}</span>
          <span className="tabular-nums">resets in {formatReset(window.resets_in_minutes!)}</span>
        </div>)}
        {credits.map((credit) => <div key={credit.account} className="truncate text-ink-faint">
          {creditText(credit)}{credits.length > 1 && ` · ${credit.account}`}
        </div>)}
      </div>,
      document.body,
    )}
  </>
}

/** One provider's name with a line per limit. `header` replaces the plain name. */
function ProviderRow({ report, header, credits = [] }: { report: ProviderUsageReport; header?: ReactNode; credits?: readonly ApiCredit[] }) {
  return <div role="group" aria-label={report.provider} className="px-2 py-0.5 text-xs">
    {header ?? <div className="flex items-center gap-2">
      <span className="min-w-0 truncate text-ink-muted">{report.provider}</span>
      {report.unavailable && <span className="ml-auto text-[11px] text-ink-faint">unavailable</span>}
    </div>}
    {report.windows.length > 0 && <Limits report={report} credits={credits} />}
  </div>
}

/** The API credits of all accounts as one limit. `spent_usd` counts gigachad's own calls, as Anthropic does not tell the balance. */
function creditWindow(credits: readonly ApiCredit[]): ProviderUsageReport["windows"][number] {
  const monthly = credits.reduce((sum, credit) => sum + credit.monthly_usd, 0)
  const spent = credits.reduce((sum, credit) => sum + (credit.is_exhausted ? credit.monthly_usd : credit.spent_usd), 0)
  const renewals = credits.map((credit) => minutesUntil(credit.renews_at))
  return { id: "api", percent: Math.min(100, (100 * spent) / monthly), resets_in_minutes: Math.min(...renewals) }
}

/** Anthropic's row for the owner: the account in use stands beside the name and opens the menu of accounts. */
function ClaudeRow({ report }: { report: ProviderUsageReport }) {
  const credits = useQuietResource(claudeApiKeysResource, false) ?? []
  // Pi switches accounts by itself: read anew with every report, so the name fits the meters below it
  usePolling(async () => { await Promise.allSettled([claudeAccountsResource.load(), claudeApiKeysResource.load()]) },
    { intervalMs: REFRESH_INTERVAL_MS, restartKey: JSON.stringify(report) })
  return <ProviderRow
    report={credits.length ? { ...report, windows: [...report.windows, creditWindow(credits)] } : report}
    credits={credits}
    header={<ClaudeAccountMenu resets={report.resets ?? []}>
      <span className="shrink-0 text-ink-muted">{report.provider}</span>
      {report.unavailable && <span className="shrink-0 text-[11px] text-ink-faint">unavailable</span>}
    </ClaudeAccountMenu>}
  />
}

const subscribeNothing = () => () => {}

/** Off in previews and agents' browsers: Anthropic refuses usage lookups that come too often. */
const useIsUsageShown = () => useSyncExternalStore(subscribeNothing, () => !isUnwatched(), () => true)

/** Keeps the usage current while the sidebar is open. Mount it once. */
export function ProviderUsagePoll() {
  const { collapsed } = useSidebar()
  const isShown = useIsUsageShown()
  usePolling(() => providerUsageResource.load(), { intervalMs: REFRESH_INTERVAL_MS, active: isShown && !collapsed, runWhileHidden: true })
  return null
}

/** Shows what `ProviderUsagePoll` loads. */
export function ProviderUsage() {
  const usage = useQuietResource(providerUsageResource, false)
  const failed = usage?.failed ?? false
  const [loading, setLoading] = useState(false)
  const [open, setOpen] = useDeviceSetting(DEVICE_SETTINGS.providerUsageOpen)
  const hostAccess = useHostAccess()
  const isShown = useIsUsageShown()
  const reported = usage?.reports
  const lacksClaude = hostAccess && reported != null && !reported.some((report) => report.provider === "anthropic")
  const reports = lacksClaude ? [...reported, NO_CLAUDE_LOGIN] : reported
  const [dashboard, setDashboard] = useState(false)

  const refresh = async () => {
    setLoading(true)
    await refreshProviderUsage()
    setLoading(false)
  }

  if (!isShown || (!failed && reports?.length === 0)) return null

  return <section aria-label="Provider usage" className="motion-fade-in group/usage mx-2 shrink-0 border-t border-divider/50 py-1">
    <div className="relative flex h-6 items-center gap-2 px-2 text-xs">
      <button
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex min-w-0 flex-1 items-center justify-between gap-2 text-ink-subtle hover:text-ink"
      >
        <span className="font-medium">Usage</span>
        {(failed || reports == null) && <span className="text-ink-faint">{failed ? "unavailable" : "…"}</span>}
      </button>
      <button aria-label="Refresh usage" disabled={loading} onClick={() => void refresh()} className={cn(HEADER_ACTION_CLASS, "left-12")}>
        <RefreshCw className={cn("h-3 w-3", loading && "animate-spin motion-reduce:animate-none")} />
      </button>
      <button aria-label="Usage dashboard" onClick={() => setDashboard(true)} className={cn(HEADER_ACTION_CLASS, "left-[4.25rem]")}>
        <BarChart3 className="h-3 w-3" />
      </button>
    </div>
    {dashboard && <FloatingWindow label="Usage dashboard" onClose={() => setDashboard(false)}>
      <LazyUsageDashboard />
    </FloatingWindow>}
    {open && <div className="max-h-48 space-y-1.5 overflow-y-auto">{(reports ?? []).map((report) => hostAccess && report.provider === "anthropic"
      ? <ClaudeRow key={report.provider} report={report} />
      : <ProviderRow key={report.provider} report={report} />)}</div>}
  </section>
}
