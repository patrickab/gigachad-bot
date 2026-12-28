// The sidebar's provider usage meters and the five-minute poll that keeps them current.
"use client"

import dynamic from "next/dynamic"
import { useState, useSyncExternalStore, type ReactNode } from "react"
import { BarChart3, RefreshCw, UserRound, Zap } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { Meter } from "@/components/ui/Meter"
import { cn } from "@/lib/utils"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { usePolling } from "@/hooks/usePolling"
import { isUnwatched } from "@/lib/perf/requestHeaders"
import { useQuietResource } from "@/hooks/useResource"
import { ErrorText } from "@/components/ui/ErrorText"
import { claudeApiKeysResource, providerUsageResource, refreshProviderUsage, type ApiCredit } from "@/lib/client"
import type { ProviderUsageReport } from "@/lib/domain/types"
import { useHostAccess } from "@/contexts/SettingsContext"
import { ClaudeAccounts, ClaudeResets, minutesUntil, type ResetOutcome } from "./ClaudeAccounts"
import { formatReset } from "./formatReset"
import { useSidebar } from "./SidebarContext"

const LazyUsageDashboard = dynamic(
  () => import("./UsageDashboard").then((m) => ({ default: m.UsageDashboard })),
  { ssr: false },
)

const REFRESH_INTERVAL_MS = 5 * 60_000
const HIGH_USAGE_PERCENT = 100

/** Stands in while Pi has no Claude login, so the owner can still choose or add an account. */
const NO_CLAUDE_LOGIN: ProviderUsageReport = { provider: "anthropic", account: null, no_limits: true, windows: [] }

const isHigh = (percent: number) => percent >= HIGH_USAGE_PERCENT

const windowLabel = (percent: number) => cn("tabular-nums", isHigh(Math.round(percent)) && "text-danger")

/** One provider's row: its name, then a line per limit with meter, window and share, joined by the reset time once opened, which also shows `children`. `actions` sit beside the name, `nested` shows right below them, opened or not. */
function AccountRow({ report, actions, nested, children }: { report: ProviderUsageReport; actions?: ReactNode; nested?: ReactNode; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  // The name's button stretches over the whole row, so that `actions` can be buttons of their own.
  return <div>
    <div className="group/row relative rounded-md px-2 py-0.5 text-xs">
      <div className="flex items-center gap-1">
        <button
          onClick={() => setOpen((value) => !value)} aria-expanded={open}
          className="min-w-0 truncate text-left text-ink-muted hover:text-ink after:absolute after:inset-0 after:rounded-md"
        >
          {report.provider}
        </button>
        {actions && <span className="relative z-10 flex shrink-0 items-center">{actions}</span>}
        {report.unavailable && <span className="ml-auto text-[11px] text-ink-faint">unavailable</span>}
      </div>
      {nested && <div className="relative z-10 -mx-2 mb-1 mt-1.5">{nested}</div>}
      {!report.unavailable && <ul className="mt-0.5 text-[10px] leading-[0.875rem] text-ink-faint">
        {/* Columns of fixed widths, so that the limits of all providers line up. */}
        {report.windows.map((window) => <li key={window.id} className={cn("grid items-center gap-x-2", open ? "grid-cols-[1fr_1.75rem_1.5rem_2.75rem]" : "grid-cols-[1fr_1.75rem_1.5rem]")}>
          <Meter percent={window.percent} />
          <span className="whitespace-nowrap text-right">{window.id}</span>
          <span className={cn("text-right text-ink-subtle", windowLabel(window.percent))}>{Math.round(window.percent)}%</span>
          {open && <span className="whitespace-nowrap text-right">{window.resets_in_minutes != null && `in ${formatReset(window.resets_in_minutes)}`}</span>}
        </li>)}
      </ul>}
    </div>
    {open && children}
  </div>
}

/** The API credits of all accounts as one limit; Anthropic tells nobody the balance, so it counts gigachad's own calls. */
function creditWindow(credits: readonly ApiCredit[]): ProviderUsageReport["windows"][number] {
  const monthly = credits.reduce((sum, credit) => sum + credit.monthly_usd, 0)
  const spent = credits.reduce((sum, credit) => sum + (credit.is_exhausted ? credit.monthly_usd : credit.spent_usd), 0)
  const renewals = credits.map((credit) => minutesUntil(credit.renews_at))
  return { id: "api", percent: Math.min(100, (100 * spent) / monthly), resets_in_minutes: Math.min(...renewals) }
}

/** What each account's credits come to, in dollars. */
function CreditLines({ credits }: { credits: readonly ApiCredit[] }) {
  return <ul className="mb-1 px-2 text-[10px] text-ink-faint">
    {credits.map((credit) => <li key={credit.account} className="truncate" title={credit.account}>
      {credit.is_exhausted ? "API credits used up or key refused" : `API: about $${credit.spent_usd.toFixed(2)} of $${credit.monthly_usd} spent`}
      {credits.length > 1 && ` · ${credit.account}`}
    </li>)}
  </ul>
}

/** Anthropic's row for the owner: an account icon opens the Claude accounts below it. */
function ClaudeRow({ report }: { report: ProviderUsageReport }) {
  const [choosing, setChoosing] = useState(false)
  // Held here: the reset just spent may leave the report, and its row with it.
  const [outcome, setOutcome] = useState<ResetOutcome>()
  const credits = useQuietResource(claudeApiKeysResource, false) ?? []
  usePolling(() => claudeApiKeysResource.load(), { intervalMs: REFRESH_INTERVAL_MS })
  return <AccountRow
    report={credits.length ? { ...report, windows: [...report.windows, creditWindow(credits)] } : report}
    actions={<>
      <button
        aria-label="Claude accounts" aria-expanded={choosing} onClick={() => setChoosing((value) => !value)}
        className={cn("rounded p-0.5 transition-opacity hover:text-ink", choosing
          ? "text-ink"
          : "text-ink-faint opacity-0 focus-visible:opacity-100 group-hover/row:opacity-100 [@media(hover:none)]:opacity-100")}
      >
        <UserRound className="h-3 w-3" />
      </button>
      {report.resets && <Zap aria-label="Limit reset available" className="h-3 w-3 text-ink" />}
    </>}
    nested={choosing && <ClaudeAccounts />}
  >
    {credits.length > 0 && <CreditLines credits={credits} />}
    {report.resets && <ClaudeResets resets={report.resets} onOutcome={setOutcome} />}
    {outcome?.failed && <ErrorText className="mb-1 px-2 text-[10px]">{outcome.text}</ErrorText>}
    {outcome && !outcome.failed && <p role="status" className="mb-1 px-2 text-[10px] text-ink-faint">{outcome.text}</p>}
  </AccountRow>
}

const subscribeNothing = () => () => {}

/** Off in previews and agents' browsers: Anthropic refuses usage lookups that come too often. */
const useIsUsageShown = () => useSyncExternalStore(subscribeNothing, () => !isUnwatched(), () => true)

/** Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once. */
export function ProviderUsagePoll() {
  const { collapsed } = useSidebar()
  const isShown = useIsUsageShown()
  usePolling(() => providerUsageResource.load(), { intervalMs: REFRESH_INTERVAL_MS, active: isShown && !collapsed, runWhileHidden: true })
  return null
}

/** Subscription usage with muted meters per limit, expandable for reset times and the Claude accounts. */
export function ProviderUsage() {
  // `ProviderUsagePoll` loads the usage, so a failure shows here and never in the startup banner.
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
    <div className="relative flex h-6 items-center px-2">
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
        className="absolute left-12 top-0.5 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover/usage:opacity-100 disabled:opacity-100"
      >
        <RefreshCw className={cn("h-3 w-3", loading && "animate-spin motion-reduce:animate-none")} />
      </button>
      <button
        aria-label="Usage dashboard" onClick={() => setDashboard(true)}
        className="absolute left-[4.25rem] top-0.5 rounded p-1 text-ink-faint opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover/usage:opacity-100"
      >
        <BarChart3 className="h-3 w-3" />
      </button>
    </div>
    {dashboard && <FloatingWindow label="Usage dashboard" onClose={() => setDashboard(false)}>
      <LazyUsageDashboard />
    </FloatingWindow>}
    {open && <div className="max-h-48 space-y-1.5 overflow-y-auto">{(reports ?? []).map((report, index) => {
      const key = `${report.provider}:${report.account ?? index}`
      return hostAccess && report.provider === "anthropic" ? <ClaudeRow key={key} report={report} /> : <AccountRow key={key} report={report} />
    })}</div>}
  </section>
}
