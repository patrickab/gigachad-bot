// The sidebar's provider usage meters and the five-minute poll that keeps them current.
"use client"

import dynamic from "next/dynamic"
import { useState, type ReactNode } from "react"
import { BarChart3, RefreshCw, UserRound, Zap } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { Meter } from "@/components/ui/Meter"
import { cn } from "@/lib/utils"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { usePolling } from "@/hooks/usePolling"
import { useResource } from "@/hooks/useResource"
import { ErrorText } from "@/components/ui/ErrorText"
import { providerUsageResource, refreshProviderUsage } from "@/lib/client"
import type { ProviderUsageReport } from "@/lib/domain/types"
import { useHostAccess } from "@/contexts/SettingsContext"
import { ClaudeAccounts, ClaudeResets, type ResetOutcome } from "./ClaudeAccounts"
import { formatReset } from "./formatReset"
import { useSidebar } from "./SidebarContext"

const LazyUsageDashboard = dynamic(
  () => import("./UsageDashboard").then((m) => ({ default: m.UsageDashboard })),
  { ssr: false },
)

const REFRESH_INTERVAL_MS = 5 * 60_000
const HIGH_USAGE_PERCENT = 100

/** Windows that never stand in for a missing five-hour one: Anthropic omits it while no session runs. */
const WEEKLY_WINDOWS = ["7d", "week"]

/** Stands in while Pi has no Claude login, so the owner can still choose or add an account. */
const NO_CLAUDE_LOGIN: ProviderUsageReport = { provider: "anthropic", account: null, no_limits: true, windows: [] }

const isHigh = (percent: number) => percent >= HIGH_USAGE_PERCENT

/** The window a row's meter shows: the five-hour one, else the first that is not weekly, else none. */
const primaryWindow = (report: ProviderUsageReport) => report.unavailable ? undefined
  : report.windows.find((window) => window.id === "5h") ?? report.windows.find((window) => !WEEKLY_WINDOWS.includes(window.id))

const windowLabel = (percent: number) => cn("tabular-nums", isHigh(Math.round(percent)) && "text-danger")

/** One provider's row: every limit's share on one line, a meter of the leading one and, once opened, the reset times and `children`. `actions` sit beside the name, `nested` shows below the row, opened or not. */
function AccountRow({ report, actions, nested, children }: { report: ProviderUsageReport; actions?: ReactNode; nested?: ReactNode; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  const window = primaryWindow(report)
  // The name's button stretches over the whole row, so that `actions` can be buttons of their own.
  return <div>
    <div className="relative flex items-center gap-1 rounded-md px-2 py-1 text-xs hover:bg-hover">
      <button
        onClick={() => setOpen((value) => !value)} aria-expanded={open}
        className="min-w-0 truncate text-left text-ink-muted after:absolute after:inset-0 after:rounded-md"
      >
        {report.provider}
      </button>
      {actions && <span className="relative z-10 flex shrink-0 items-center">{actions}</span>}
      <span className="ml-auto flex shrink-0 gap-2 text-[11px] text-ink-subtle">
        {report.unavailable
          ? <span className="text-ink-faint">unavailable</span>
          : report.windows.map((window) => <span key={window.id}>
            <span className="text-ink-faint">{window.id}</span> <span className={windowLabel(window.percent)}>{Math.round(window.percent)}%</span>
          </span>)}
      </span>
    </div>
    {window && <div className="mx-2 mb-1"><Meter percent={window.percent} /></div>}
    {open && <ul className="mb-1 space-y-1 px-2">
      {report.windows.map((window) => <li key={window.id} className="grid grid-cols-[max-content_2.5rem_5rem] items-baseline gap-2 text-[10px] text-ink-faint">
        <span className="min-w-5 shrink-0 uppercase">{window.id}</span>
        <span className={cn("text-right", windowLabel(window.percent))}>{Math.round(window.percent)}%</span>
        <span className="text-right">{window.resets_in_minutes != null && `in ${formatReset(window.resets_in_minutes)}`}</span>
      </li>)}
    </ul>}
    {open && children}
    {nested}
  </div>
}

/** Anthropic's row for the owner: an account icon opens the Claude accounts below it. */
function ClaudeRow({ report }: { report: ProviderUsageReport }) {
  const [choosing, setChoosing] = useState(false)
  // Held here: the reset just spent may leave the report, and its row with it.
  const [outcome, setOutcome] = useState<ResetOutcome>()
  return <AccountRow
    report={report}
    actions={<>
      <button
        aria-label="Claude accounts" aria-expanded={choosing} onClick={() => setChoosing((value) => !value)}
        className={cn("rounded p-0.5 hover:text-ink", choosing ? "text-ink" : "text-ink-faint")}
      >
        <UserRound className="h-3 w-3" />
      </button>
      {report.resets && <Zap aria-label="Limit reset available" className="h-3 w-3 text-ink" />}
    </>}
    nested={choosing && <ClaudeAccounts />}
  >
    {report.resets && <ClaudeResets resets={report.resets} onOutcome={setOutcome} />}
    {outcome?.failed && <ErrorText className="mb-1 px-2 text-[10px]">{outcome.text}</ErrorText>}
    {outcome && !outcome.failed && <p role="status" className="mb-1 px-2 text-[10px] text-ink-faint">{outcome.text}</p>}
  </AccountRow>
}

/** Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once. */
export function ProviderUsagePoll() {
  const { collapsed } = useSidebar()
  usePolling(() => providerUsageResource.load(), { intervalMs: REFRESH_INTERVAL_MS, active: !collapsed, runWhileHidden: true })
  return null
}

/** Subscription usage with muted meters per limit, expandable for reset times and the Claude accounts. */
export function ProviderUsage() {
  // `ProviderUsagePoll` loads the usage, so a failure shows here and never in the startup banner.
  const usage = useResource(null, providerUsageResource, false)
  const failed = usage?.failed ?? false
  const [loading, setLoading] = useState(false)
  const [open, setOpen] = useDeviceSetting(DEVICE_SETTINGS.providerUsageOpen)
  const hostAccess = useHostAccess()
  const reported = usage?.reports
  const lacksClaude = hostAccess && reported != null && !reported.some((report) => report.provider === "anthropic")
  const reports = lacksClaude ? [...reported, NO_CLAUDE_LOGIN] : reported
  const [dashboard, setDashboard] = useState(false)

  const refresh = async () => {
    setLoading(true)
    await refreshProviderUsage()
    setLoading(false)
  }

  if (!failed && reports?.length === 0) return null

  return <section aria-label="Provider usage" className="motion-fade-in group/usage mx-2 shrink-0 border-t border-divider/50 py-2">
    <div className="relative flex h-7 items-center px-2">
      <button
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex min-w-0 flex-1 items-center justify-between gap-2 text-xs text-ink-subtle hover:text-ink"
      >
        <span className="font-medium">Usage</span>
        {(failed || reports == null) && <span className="text-ink-faint">{failed ? "unavailable" : "…"}</span>}
      </button>
      <button
        aria-label="Refresh usage" disabled={loading} onClick={() => void refresh()}
        className="absolute left-12 top-1 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover/usage:opacity-100 disabled:opacity-100"
      >
        <RefreshCw className={cn("h-3 w-3", loading && "animate-spin motion-reduce:animate-none")} />
      </button>
      <button
        aria-label="Usage dashboard" onClick={() => setDashboard(true)}
        className="absolute left-[4.25rem] top-1 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover/usage:opacity-100"
      >
        <BarChart3 className="h-3 w-3" />
      </button>
    </div>
    {dashboard && <FloatingWindow label="Usage dashboard" onClose={() => setDashboard(false)}>
      <LazyUsageDashboard />
    </FloatingWindow>}
    {open && <div className="mt-1 max-h-48 overflow-y-auto">{(reports ?? []).map((report, index) => {
      const key = `${report.provider}:${report.account ?? index}`
      return hostAccess && report.provider === "anthropic" ? <ClaudeRow key={key} report={report} /> : <AccountRow key={key} report={report} />
    })}</div>}
  </section>
}
