// The sidebar's provider usage meters and the five-minute poll that keeps them current.
"use client"

import dynamic from "next/dynamic"
import { useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { BarChart3, RefreshCw } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { Meter } from "@/components/ui/Meter"
import { cn } from "@/lib/utils"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { usePolling } from "@/hooks/usePolling"
import { useResource } from "@/hooks/useResource"
import { providerUsageResource, refreshProviderUsage } from "@/lib/client"
import type { ProviderUsageReport } from "@/lib/domain/types"
import { useHostAccess } from "@/contexts/SettingsContext"
import { ClaudeAccounts } from "./ClaudeAccounts"
import { useSidebar } from "./SidebarContext"

const LazyUsageDashboard = dynamic(
  () => import("./UsageDashboard").then((m) => ({ default: m.UsageDashboard })),
  { ssr: false },
)

const REFRESH_INTERVAL_MS = 5 * 60_000
const HIGH_USAGE_PERCENT = 100

/** Stands in while Pi has no Claude login, so the owner can still choose or add an account. */
const NO_CLAUDE_LOGIN: ProviderUsageReport = { provider: "anthropic", account: null, no_limits: true, windows: [] }

export function formatReset(minutes: number): string {
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return minutes % 60 ? `${hours}h ${minutes % 60}m` : `${hours}h`
  const days = Math.floor(hours / 24)
  return hours % 24 ? `${days}d ${hours % 24}h` : `${days}d`
}

const isHigh = (percent: number) => percent >= HIGH_USAGE_PERCENT

// A weekly limit never stands in for a missing 5-hour one: Anthropic omits it while no session runs.
const WEEKLY_WINDOWS = ["7d", "week"]

/** The window a row leads with: the 5-hour one, else the first that is not weekly (Mistral's monthly budget). */
const primaryWindow = (report: ProviderUsageReport) =>
  report.windows.find((window) => window.id === "5h") ?? report.windows.find((window) => !WEEKLY_WINDOWS.includes(window.id))

const windowName = (id: string) => (id === "5h" ? "5-hour" : id)

function UsagePercentage({ percent, label }: { percent: number | null; label: string }) {
  const rounded = percent == null ? null : Math.round(percent)
  return <span aria-label={`${label}: ${rounded == null ? "unavailable" : `${rounded}%`}`} className={cn("shrink-0 text-right tabular-nums", rounded != null && isHigh(rounded) ? "text-danger" : "text-ink-subtle")}>{rounded == null ? "—" : `${rounded}%`}</span>
}

/** One provider's row; `children` show below its limits once it is opened. */
function AccountRow({ report, children }: { report: ProviderUsageReport; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  if (report.unavailable && !children) return <div className="flex items-baseline gap-2 px-2 pt-1 pb-1.5 text-xs">
    <span className="shrink-0 text-ink">{report.provider}</span>
    <span className="ml-auto shrink-0 text-ink-faint">unavailable</span>
  </div>
  const window = primaryWindow(report)
  return <div>
    <button
      onClick={() => setOpen((value) => !value)} aria-expanded={open}
      aria-label={report.provider}
      className="flex w-full items-baseline gap-2 rounded-md px-2 py-1 text-left text-xs hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
    >
      <span className="min-w-0 truncate text-ink-muted">{report.provider}</span>
      {report.unavailable
        ? <span className="ml-auto shrink-0 text-ink-faint">unavailable</span>
        : <span className="ml-auto"><UsagePercentage percent={window?.percent ?? null} label={`${windowName(window?.id ?? "5h")} usage`} /></span>}
    </button>
    {window && <div className="mx-2 mb-1"><Meter percent={window.percent} /></div>}
    {open && <ul className="mb-1 space-y-1 px-2">
      {report.windows.map((window) => <li key={window.id} className="grid grid-cols-[max-content_2.5rem_5rem] items-baseline gap-2 text-[10px] text-ink-faint">
        <span className="min-w-5 shrink-0 uppercase">{window.id}</span>
        <span className={cn("text-right tabular-nums", isHigh(Math.round(window.percent)) && "text-danger")}>{Math.round(window.percent)}%</span>
        <span className="text-right">{window.resets_in_minutes != null && `in ${formatReset(window.resets_in_minutes)}`}</span>
      </li>)}
    </ul>}
    {open && children}
  </div>
}

/** Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once. */
export function ProviderUsagePoll() {
  const { collapsed } = useSidebar()
  usePolling(() => providerUsageResource.load(), { intervalMs: REFRESH_INTERVAL_MS, active: !collapsed, runWhileHidden: true })
  return null
}

/** Subscription usage with muted meters, expandable for other limits and reset times. */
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
  const leastUsed = (reports ?? []).reduce<number | null>((least, report) => {
    const window = report.unavailable ? undefined : primaryWindow(report)
    return window && (least == null || window.percent < least) ? window.percent : least
  }, null)

  return <section aria-label="Provider usage" className="motion-fade-in group/usage mx-2 shrink-0 border-t border-divider/50 py-2">
    <div className="relative flex h-7 items-center px-2">
      <button
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex min-w-0 flex-1 items-center justify-between gap-2 text-xs text-ink-subtle hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
      >
        <span className="font-medium">Usage</span>
        {failed ? <span className="text-ink-faint">unavailable</span> : reports == null ? <span className="text-ink-faint">…</span> : <UsagePercentage percent={leastUsed} label="Least used" />}
      </button>
      <button
        aria-label="Refresh usage" disabled={loading} onClick={() => void refresh()}
        className="absolute left-12 top-1 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted group-hover/usage:opacity-100 disabled:opacity-100"
      >
        <RefreshCw className={cn("h-3 w-3", loading && "animate-spin motion-reduce:animate-none")} />
      </button>
      <button
        aria-label="Usage dashboard" onClick={() => setDashboard(true)}
        className="absolute left-[4.25rem] top-1 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted group-hover/usage:opacity-100"
      >
        <BarChart3 className="h-3 w-3" />
      </button>
    </div>
    {/* In the body: the sidebar is a layer of its own, below a chat's composer */}
    {dashboard && createPortal(<FloatingWindow label="Usage dashboard" onClose={() => setDashboard(false)} panelClassName="h-[80vh] max-h-full max-w-4xl">
      <LazyUsageDashboard />
    </FloatingWindow>, document.body)}
    {open && <div className="mt-1 max-h-48 space-y-1 overflow-y-auto">{(reports ?? []).map((report, index) => <AccountRow key={`${report.provider}:${report.account ?? index}`} report={report}>{hostAccess && report.provider === "anthropic" ? <ClaudeAccounts /> : null}</AccountRow>)}</div>}
  </section>
}
